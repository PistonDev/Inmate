import sys
from peft import PeftModel
from dataclasses import dataclass
from transformers import AutoModelForCausalLM, AutoTokenizer

from components import Model, Personality

class TextFormat:
    AFFIXES = {
        "USER" : {
            "PREFIX" : "[USER]"
        },

        "MODEL" : {
            "PREFIX" : "[ASSISTANT]"
        }
    }

    BREAKERS = {
        "EXIT" : "EXITING...",
        "FAIL" : "FAILURE...",
        "OVERFLOW" : "BUFFER OVERFLOW..."
    }

    ROLE_SEPARATOR = " >>> "

    def __concord__(*args) -> str:
        return "".join(args)

    def __sentence__(phrase: str, clause: str) -> str:
        return TextFormat.__concord__(phrase, clause)

class Phrase:

    @dataclass
    class User:
        init: str = TextFormat.__concord__(TextFormat.AFFIXES["USER"]["PREFIX"], TextFormat.ROLE_SEPARATOR)

    @dataclass
    class Model:
        init: str = TextFormat.__concord__(TextFormat.AFFIXES["MODEL"]["PREFIX"], TextFormat.ROLE_SEPARATOR)

        def exit() -> str:
            return TextFormat.__sentence__(Phrase.Model.init, TextFormat.BREAKERS["EXIT"])

        def fail() -> str:
            return TextFormat.__sentence__(Phrase.Model.init, TextFormat.BREAKERS["FAIL"])

        def input(msg: str) -> str:
            return TextFormat.__sentence__(Phrase.Model.init, msg)


def display(msg: str, early_sp: bool = False, later_sp: bool = False):
    sstream = "\n" * early_sp + msg + "\n" * later_sp

    sys.stdout.write(sstream)
    sys.stdout.flush()

@dataclass
class Prompt:
    focus: bool = False
    msg: str | None = None

def convert_to_prompt(msg: str, focus: bool = False) -> Prompt:
    return Prompt(
        msg = msg,
        focus = focus
    )

class PromptRequest:
    def __init__(self):
        self.recent_model: Model = None
        self.recent_personality: Personality = None

        self.tokenizer: AutoTokenizer = None
        self.call_model: AutoModelForCausalLM = None

        self.prompt_logs: dict[int, list[Prompt, str] | None] = {}

        self.deliver_status = 0

    def check_buffer(self) -> bool:
        return self.deliver_status

    def deliver(self, prompt: Prompt, model: Model, personality: Personality):
        pt_idx = len(self.prompt_logs)

        if self.deliver_status:
            raise BufferError(TextFormat.BREAKERS["OVERFLOW"])

        # ensure using latest picked model and personality
        if self.recent_model is None or self.recent_personality is None or self.recent_model.name != model.name or self.recent_personality.name != personality.name:

            self.recent_model = model
            self.recent_personality = personality

            self.tokenizer = AutoTokenizer.from_pretrained(self.recent_model.repo)

            self.call_model = AutoModelForCausalLM.from_pretrained(
                self.recent_model.repo,
                dtype = "auto",
                device_map = "auto"
            )

            if self.recent_personality.adapter_path:
                self.call_model = PeftModel.from_pretrained(
                    self.call_model,
                    self.recent_personality.adapter_path
                )

        messages = [
            {"role" : "user", "content" : prompt.msg}
            ]

        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize = False,
            add_generation_prompt = True,
            enable_thinking = prompt.focus
        )
        model_inputs = self.tokenizer([text], return_tensors = "pt").to(self.call_model.device)

        # get output ids
        generated_ids = self.call_model.generate(
            **model_inputs,
            max_new_tokens = 256
        )

        output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()

        # parsing thinking context
        try:
            index = len(output_ids) - output_ids[::-1].index(151668)
        except ValueError:
            index = 0

        content = self.tokenizer.decode(output_ids[index:], skip_special_tokens = True).strip("\n")

        self.prompt_logs[pt_idx] = [prompt, content]

        self.deliver_status = 1

    def receive(self) -> str:
        answer: str = ""

        if self.deliver_status:
            try:
                answer = self.prompt_logs[len(self.prompt_logs) - 1][1]
            except (KeyError, IndexError):
                answer = TextFormat.BREAKERS["FAIL"]

            self.deliver_status = 0

        return answer