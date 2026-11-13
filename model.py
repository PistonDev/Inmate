# load config

from dataclasses import dataclass
from huggingface_hub import HfApi

import os, json

@dataclass
class Model:
    name: str
    priority: int

def parse_config(f_path: str) -> list[Model]:
    models: list[Model] = []

    if os.path.isfile(f_path):
        with open(file = f_path, mode = "r") as file:
            try:
                read_models = json.load(file)["models"]

                for model in read_models:

                    details: Model = None
                    details.name = model["name"]
                    details.priority = model["priority"]

                    models.append(details)

            except Exception as e:
                print("error: ", e)

            file.close()
    return models

# pick available model

class PreferredModel:
    def __init__(self, models: list[Model]):
        avail_models = self.check_models(models)

    def check_models(self, models: list[Model]) -> list[Model]:
        pass