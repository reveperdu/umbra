import argparse
import base64
import json
import logging
import os
import re
import readline  # noqa: F401
import subprocess
import sys
from typing import Any, Callable
import requests
from dataclasses import dataclass

USE_GUI = True
LOG_LEVEL = logging.INFO
# note for latin text (most shell) where roughly 4 char=1 token,
# but for cjk text about 1.5 char=1 token
SHELL_RESULT_TRUNC = 20000


class gui:
    # this should be composable, so ideally a file-module, but i want single-file, so a dummy class.
    # considerations: tkinter is dependency-free but too crude. pyside6 is more heavy-duty,
    # zenity is feature-rich, but requires subprocess and linux-specific.
    def ask_file():
        # zenity file selection gives a trailing newline.
        return subprocess.run(
            ["zenity", "--file-selection"],
            capture_output=True,
            check=False,
            text=True,
        ).stdout.strip()

    def ask_text():
        return subprocess.run(
            ["zenity", "--text-info", "--editable"],
            capture_output=True,
            check=False,
            text=True,
        ).stdout


class agent_tools:
    keywords = "load_image"

    def call(cmdtext: str):
        action, *args = cmdtext.split()
        if action == "load_image":
            fname = "image.png" if len(args) == 0 else args[0]
            context_append_image(fname)


def init_context() -> list[dict[str, str]]:
    sysprompt = ""
    for fname in config["agent"]["sysprompt_files"]:
        with open(fname) as f:
            contents = f.read()
            sysprompt = sysprompt + f"\n# {fname}\n" + contents
    init_messages = [
        {"role": "system", "content": sysprompt},
        {
            "role": "user",
            "content": '\n[SYSTEM] This is the "session header" section. By default this is intended to store summaries of truncated contexts.\n[EMPTY]',
        },
    ]
    return init_messages


def record_usage(usage_data: dict):
    tstat = cur_state.token_stats
    if "prompt_tokens_details" in usage_data:
        cache = usage_data["prompt_tokens_details"]["cached_tokens"]
    else:
        # in google's oai api, when input misses cache entirely
        # (ie. cache=0), "prompt_tokens_details" is not returned?
        cache = 0
    tstat["cache"] += cache
    tstat["input"] += usage_data["prompt_tokens"] - cache
    tstat["output"] += usage_data["completion_tokens"]
    tstat["total"] = tstat["input"] + tstat["cache"] + tstat["output"]
    tstat["last_context"] = usage_data["prompt_tokens"]


def generate(context: list[dict], config: dict) -> str:
    header = {
        "Authorization": "Bearer " + apikey,
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    data = {"messages": context} | config["model_config"]
    resp = requests.post(config["url"], headers=header, json=data)
    resp.raise_for_status()
    data = resp.json()
    logger.debug(data)
    record_usage(data["usage"])
    return data["choices"][0]["message"]["content"]


def exec_shell(cmd: str):
    shell_result = subprocess.run(
        cmd, shell=True, capture_output=True, check=False, text=True
    )
    shell_output = shell_result.stdout + shell_result.stderr
    if shell_output == "":
        # letting the agent know the output is empty,
        # rather than leaving an ambiguous `[SHELL]` in the context
        shell_output = "(no output)"
    if len(shell_output) > SHELL_RESULT_TRUNC:
        shell_output = shell_output[:SHELL_RESULT_TRUNC] + "...(too long, truncated)"
        logger.info("shell command returned very long output(truncated): " + cmd)
    elif len(shell_output) > SHELL_RESULT_TRUNC / 4:
        logger.info("shell command returned very long output(not truncated): " + cmd)
    if shell_result.returncode != 0:
        logger.warning("shell command returned non-zero")
    logger.debug("shell output:\n" + shell_output)
    return shell_output


def process_model_output(output: str):
    # after the model repeatedly mix the shell command
    # and freeform text, (particularly on non-cot)
    # pairing [/RUN] is added to address this.
    mo = re.search(r"(?s)\[RUN\](.*?)\[/RUN\]", output)
    if mo:
        msg_head, cmd, msg_tail = output[: mo.start()], mo[1], output[mo.end() :]
        if msg_head:
            print(msg_head)
        if cmd.split()[0] in agent_tools.keywords:
            logger.info("tool call: "+cmd)
            agent_tools.call(cmd)
        else:
            # NOTE using check=true will raise exception on error, making shell_result_obj invalid.
            # but the agent needs to see the error message, so check=false makes this more intuitive.
            if (
                "allow_shell" in config["agent"]
                and config["agent"]["allow_shell"] is False
            ):
                shell_output = "sorry, shell is not permitted in this environment."
            else:
                logger.info("shell: " + cmd)
                shell_output = exec_shell(cmd)
            cur_state.context.append(
                {"role": "user", "content": "[SHELL]" + shell_output}
            )
        if msg_tail:
            print(msg_tail)
    else:
        cur_state.should_generate = False
        out_str = "\n" + output + "\n"
        print(out_str)


def iter_context(
    op: Callable[[str], str] | str,
    cond: Callable[[str], bool] | None = None,
    text_only=True,
):
    # mainly for truncating purposes.
    if isinstance(op, str) and cond is None:
        logger.warning(
            "calling iter_context with arguments that will fill all context with same text!! ignored."
        )
        return
    for msg in cur_state.context:
        if msg["role"] != "system":  # don't touch sysprompt!!
            if isinstance(msg["content"], str) or not text_only:
                if cond is None or cond(msg["content"]):
                    if isinstance(op, str):
                        msg["content"] = op
                    else:
                        msg["content"] = op(msg["content"])


def trunc_context(*args: str):
    # a very crude impl to truncate the context, but any act of modifying the context should require caution.
    # when in doubt, use save to inspect context.
    # no default, but passing a single integer counts as "keep last n messages"
    if len(args) == 0:
        logger.warning("truncation is called without arguments. ignoring.")
        return
    match args[0]:
        case "image":
            # in effect, this is truncating all list-messages (for now)
            iter_context(
                "<image truncated>", lambda msg: isinstance(msg, list), text_only=False
            )
        case "shell":
            iter_context("[SHELL] <truncated>", lambda msg: msg.startswith("[SHELL]"))
            logger.info("all shell outputs removed.")
        case "shellcom":
            # for cases when the model outputs long heredocs that will otherwise
            # stick in the context for long.
            iter_context(
                lambda msg: re.sub(
                    r"(?s)\[RUN\](.*?)\[/RUN\]", "<shell command truncated>", msg
                )
            )
            logger.info("all shell commands removed.")
        case "length":
            # truncate any (text) message above a certain length. should be handy.
            if len(args) < 2:
                logger.warning('invalid arguments to "trunc length"')
                return
            trunc_len = int(args[1])
            if trunc_len < 50:
                logger.warning(
                    f"unreasonably short trunc length: {trunc_len}, ignored."
                )
                return
            iter_context(
                lambda msg: msg[:trunc_len] + "...<truncated>",
                lambda msg: len(msg) > trunc_len,
            )
            logger.info(f"truncating messages to length: {trunc_len}")
        case _:
            if args[0].isdigit():
                n_keep = int(args[0])
                if n_keep <= 1:
                    logger.warning(
                        "invalid value for truncation.at least 2 items should be kept (1 user + 1 assistant)"
                    )
                    return
                if n_keep % 2 != 0:
                    logger.warning("n_keep for keep_last_n truncation is not even.")
                system_msg = [
                    msg for msg in cur_state.context if msg["role"] == "system"
                ]
                keep_msg = cur_state.context[-n_keep:]
                notice_msg = [
                    {
                        "role": "user",
                        "content": "[SYSTEM] earlier context has been discarded.",
                    }
                ]
                stash_msg = [cur_state.context[cur_state.idx_stash]]
                cur_state.context = system_msg + stash_msg + notice_msg + keep_msg
                t = str(keep_msg[0]["content"])
                if len(t) > 100:
                    t = t[:100] + "..."
                logger.info("context truncated to message:\n" + t)
            else:
                logger.warning("invalid mode for trunc command: " + args[0])


def context_append_image(path: str, text_msg: None | str = None):
    # accepts both filename and dirname
    # the need to load multiple images is from the potential of optical compression,
    # in working with long text.
    logger.info("reading image(s) from: "+path )
    mm_content = []  # mm=multimodal
    if os.path.isdir(path):
        with os.scandir(path) as entries:
            files = [
                e.path
                for e in entries
                if e.path.endswith((".png", ".jpg", ".jpeg", ".webp"))
            ]
    else:
        files = [path]
    for fname in files:
        with open(fname, "rb") as f:
            base64_str = base64.b64encode(f.read()).decode("utf-8")
            mm_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{base64_str}"},
                }
            )
    if isinstance(text_msg, str):
        mm_content.append(
            {
                "type": "text",
                "text": text_msg,
            }
        )
    cur_state.context.append(
        {
            "role": "user",
            "content": mm_content,
        }
    )


def handle_user_command(cmdtext: str):
    if not cmdtext.strip():
        logger.warning("empty command. doing nothing.")
        return
    cmd, *args = cmdtext.split()
    match cmd:
        case "load":
            # load from the direct output of context,overwriting whatever current context.
            fname = "session-log.json" if len(args) == 0 else args[0]
            with open(fname, "r") as f:
                cur_state.context = json.load(f)
        case "save":
            fname = "session-log.json" if len(args) == 0 else args[0]
            with open(fname, "w") as f:
                json.dump(cur_state.context, f, ensure_ascii=False, indent=4)
        case "exit":
            sys.exit(0)
        case "token":
            print(cur_state.token_stats)
        case "mline":
            # multiline input
            if USE_GUI:
                user_input_mline = gui.ask_text()
                if user_input_mline == "":
                    logger.info("multiline input cancelled")
                    return
                else:
                    print(">" + user_input_mline)
            else:
                print("please input heredoc-like text, end with EOF")
                user_input_mline = ""
                line = input()
                while line != "EOF":
                    user_input_mline += line + "\n"
                    line = input()
            cur_state.context.append({"role": "user", "content": user_input_mline})
            cur_state.should_generate = True
        case "trunc":
            trunc_context(*args)
        case "image":
            # in doc examples the message included a text query accompanying the image,
            # but possibly not need
            # msg="[image]"
            # also, this action is supposed to be "included an external data to chat",
            # so "should generate" is not set to true after.
            if len(args) == 0 and USE_GUI:
                fname = gui.ask_file()
                if fname == "":
                    logger.info("file selection cancelled.")
                    return
            else:
                fname = "image.png" if len(args) == 0 else args[0]
            context_append_image(fname)
        case "stash":
            tmp = cur_state.context[cur_state.idx_stash]["content"]
            # tmp used for clarity, but note it does not hold a reference due to how python works
            if tmp.endswith("[EMPTY]"):
                cur_state.context[cur_state.idx_stash]["content"] = tmp.removesuffix(
                    "[EMPTY]"
                )
            stash_str = f"\n{cur_state.context[-1]['role']}:{cur_state.context[-1]['content']}\n"
            cur_state.context[cur_state.idx_stash]["content"] += stash_str
            logger.info(
                "stashed last message. note changing the stash may invalidate input cache. use with trunc."
            )

        case _:
            if cmd in prompt_macro:
                cur_state.context.append({"role": "user", "content": prompt_macro[cmd]})
                cur_state.should_generate = True
            else:
                logger.info("command not found: " + cmd)


def mainloop():
    if not cur_state.should_generate:
        user_input = input("> ")
        if user_input.startswith("/"):
            handle_user_command(user_input.removeprefix("/"))
        elif not user_input.strip():
            logger.warning("input is empty. doing nothing")
        else:
            cur_state.context.append({"role": "user", "content": user_input})
            cur_state.should_generate = True
    if cur_state.should_generate:
        model_output = generate(cur_state.context, config["api"])
        cur_state.context.append({"role": "assistant", "content": model_output})
        process_model_output(model_output)


# finally, a dataclass to prevent a portion of possible errors.
# note that idx_stash points to the index of the stash section
# in the context and should be used to access it, normally its just 1 (the 2nd item)
# right after system prompt, but again, caution is a must when handling context,
# which is and will remain one of the most important variables in this code.
# also, the stash may be used as a generic informative session header.
@dataclass
class CurrentState:
    context: list[dict[str, str | Any]]
    token_stats: dict[str, int]
    idx_stash: int = 1
    should_generate: bool = False


if __name__ == "__main__":
    # setting up
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    config_path = "config.json"
    if args.config is not None:
        config_path = args.config
    with open(config_path) as f:
        config = json.load(f)
    if "prompt_macro_path" in config["agent"]:
        with open(config["agent"]["prompt_macro_path"]) as f:
            prompt_macro = json.load(f)
    else:
        prompt_macro = {}
    if args.verbose:
        LOG_LEVEL = logging.DEBUG

    # the core idea is, the system prompt is, concating a series of text files...
    # but that was the idea that the prompt should be tuned by the ai itself as appropriate,
    # however it is unnecessary if the prompt is maintained manually...
    # using md for convention, but i don't expect ##s and **s in the prompt itself.
    init_tstats = {
        "input": 0,
        "cache": 0,
        "output": 0,
        "total": 0,
        "last_context": 0,
    }
    cur_state = CurrentState(context=init_context(), token_stats=init_tstats)
    logger = logging.getLogger(__name__)
    logging.basicConfig(level=LOG_LEVEL, format="%(levelname)s:%(message)s")
    if "API_KEY" in os.environ:
        apikey = os.environ["API_KEY"]
    else:
        logger.warning("No API Key Found.")
    while True:
        try:
            mainloop()
        except KeyboardInterrupt:
            cur_state.should_generate = False
        except requests.HTTPError as e:
            if len(e.response.text) < 100:
                rtext = e.response.text
            else:
                rtext = e.response.text[:100] + "..."
            cur_state.should_generate = False
            logger.warning(
                f"received http code {e.response.status_code},"
                + f"the response reads:\n{rtext}"
            )
        except requests.ConnectionError as e:
            cur_state.should_generate = False
            logger.warning(e)
        except FileNotFoundError as e:
            cur_state.should_generate = False
            logger.warning(e)
