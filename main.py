import os, sys

import model
from serialization.parsers import Parser
from prompt import convert_to_prompt, PromptRequest, Phrase, TextFormat, display

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

class Assistant:
    def __init__(self):
        self.request = PromptRequest()

        self.best_model = None
        self.picked_personality = None

    def decides(self):

        # pick model
        models = Parser.JSON.parse_model_config("config.json")

        if models:
            self.best_model = model.FilterModel(models).get_preferred_model()

        # pick personality
        personalities = Parser.JSON.parse_personalities("personality.json")

        if personalities:
            input_personality: str = None

            try:
                input_personality = sys.argv[1]
            except IndexError:
                input_personality = "normal"

            if input_personality in [personality.name for personality in personalities]:
                self.picked_personality = next((personality for personality in personalities if personality.name == input_personality), None)

        display(f"best model : {self.best_model.name} picked.", 1, 1)
        display(f"personality : {self.picked_personality.name} picked", 0, 1)

    def works(self):
        if self.best_model:
            keep_itr = True

            while keep_itr:
                keep_itr = False

                input_msg = input(Phrase.User.init)

                if input_msg in ['q', 'quit', 'exit', '', ' ']:
                    continue

                self.request.deliver(prompt = convert_to_prompt(input_msg), model = self.best_model)

                if self.request.check_buffer():
                    keep_itr = True

                    display(Phrase.Model.input(self.request.receive()), 0, 2)

            display(Phrase.Model.exit(), 1, 1)

        else:
            raise SystemError(TextFormat.__sentence__(Phrase.Model.fail(), TextFormat.BREAKERS["FAIL"]), 1, 1)

if __name__ == '__main__':
    assistant = Assistant()
    assistant.decides()
    assistant.works()
