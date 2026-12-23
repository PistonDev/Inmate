# load config

from dataclasses import dataclass
from huggingface_hub import HfApi

import os, json

@dataclass
class Model:
    name: str | None = None
    repo: str | None = None
    priority: int | None = None
    available: bool | None = None
    latest_commit: str | None = None

def parse_config(f_path: str) -> list[Model]:
    models: list[Model] = []

    if os.path.isfile(f_path):
        with open(file = f_path, mode = "r") as file:
            try:
                read_models = json.load(file)["models"]

                for model in read_models:

                    details = Model()
                    details.name = model["name"]
                    details.repo = model["repo"]
                    details.priority = model["priority"]

                    models.append(details)

            except Exception as e:
                print("error: ", e)

            file.close()
    return models

# pick available model

class FilterModel:
    def __init__(self, models: list[Model]):
        self.api = HfApi()
        self.usable_models = self.check_models(models)

    def check_models(self, models: list[Model]) -> list[Model]:
        available = []

        for model in models:
            try:
                print(f"checking model: {model.name}")

                info = self.api.model_info(model.repo)

                model.available = True
                model.latest_commit = info.sha

                available.append(model)

                print(f"latest commit : {model.latest_commit}")

            except Exception as e:
                model.available = False

                print(f"unavailable!")
                print(f"reason: {e}")

        available.sort(key = lambda m: m.priority, reverse = True)
        return available

    def get_preferred_model(self) -> Model | None:
        if self.usable_models:
            return self.usable_models[-1]
        return None