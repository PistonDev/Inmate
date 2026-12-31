import os, sys

import model
from serialization.parsers import Parser
from prompt import convert_to_prompt, PromptRequest, Phrase, TextFormat

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

class Assistant:
    def __init__(self):
        self.request = PromptRequest()

        self.best_model = None
        self.picked_personality = None

    def decides(self):

        # pick personality
        personalities = Parser.JSON.parse_personalities("personality.json")
        personality_names = [personality.name for personality in personalities]

        if personalities:
            input_personality: str = None

            try:
                input_personality = sys.argv[1]
            except IndexError:
                input_personality = "normal"

            if input_personality in personality_names:
                self.picked_personality = next((personality for personality in personalities if personality.name == input_personality), None)

        # pick model
        models = Parser.JSON.parse_model_config("config.json")
        model_names = [model.name for model in models]
    
        if self.picked_personality and models:

            req_models = []

            for model_name in self.picked_personality.base_and_dataset.keys():
                if model_name in model_names:
                    req_models.append(next((model for model in models if model.name == model_name), None))

            if req_models:
                self.best_model = model.FilterModel(req_models).get_preferred_model()
        
        if not self.best_model:
            TextFormat.display(f"Oops! no model was found.", 2, 2)

        TextFormat.decorate_and_display(f"best model : {self.best_model.repo} picked.", 1, 1, symbol = "@")
        TextFormat.decorate_and_display(f"personality : {self.picked_personality.name} picked.", 1, 1, symbol = "%")

    def works(self):
        if self.best_model and self.picked_personality:
            keep_itr = True

            while keep_itr:
                keep_itr = False

                input_msg = input(Phrase.User.init)

                if input_msg in ['q', 'quit', 'exit', '', ' ']:
                    break

                self.request.deliver(prompt = convert_to_prompt(input_msg), model = self.best_model, personality = self.picked_personality)

                if self.request.check_buffer():
                    keep_itr = True

                    TextFormat.display(Phrase.Model.input(self.request.receive()), 0, 2)

            TextFormat.display(Phrase.Model.exit(), 1, 1)

        else:
            raise SystemError(Phrase.Model.fail(), 1, 1)

if __name__ == '__main__':
    assistant = Assistant()
    assistant.decides()
    assistant.works()
