import os

import model
from prompt import convert_to_prompt, PromptRequest, Phrase, TextFormat, display

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

class Assistant:
    def __init__(self):
        self.request = PromptRequest()

    def init_system(self):
        models = model.parse_config("config.json")

        best_model = model.FilterModel(models).get_preferred_model()

        if best_model:
            display(f"best model : {best_model.name} picked.", 1, 1)

            display("Initating model...\n", 0, 1)

            keep_itr = True

            while keep_itr:
                keep_itr = False

                input_msg = input(Phrase.User.init)

                if input_msg in ['q', 'quit', 'exit', '', ' ']:
                    continue

                self.request.deliver(prompt = convert_to_prompt(input_msg), model = best_model)

                if self.request.check_buffer():
                    keep_itr = True

                    display(Phrase.Model.input(self.request.receive()), 0, 2)

            display(Phrase.Model.exit(), 1, 1)

        else:
            raise SystemError(TextFormat.__sentence__(Phrase.Model.fail(), TextFormat.BREAKERS["FAIL"]), 1, 1)

if __name__ == '__main__':
    assistant = Assistant()

    assistant.init_system()
