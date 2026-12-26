import os, json

from components import (Model, 
                        Personality)

class Parser:

    def file_exists(fpath: str) -> bool:
        return os.path.isfile(fpath)

    class JSON:

        DIR_PREFIX = "structured/"

        def parse_model_config(fpath: str) -> list[Model]:
            fpath = Parser.JSON.DIR_PREFIX + fpath
            models = []

            if Parser.file_exists(fpath):
                with open(file = fpath, mode = "r") as file:
                    try:
                        read_models = json.load(file)["models"]

                        for model in read_models:

                            details = Model(
                                name = model["name"],
                                repo = model["repo"],
                                priority = model["priority"]
                            )
                            models.append(details)
                    except Exception as e:
                        raise e

                    file.close()
            return models

        def parse_personalities(fpath: str) -> list[Personality]:
            fpath = Parser.JSON.DIR_PREFIX + fpath
            personalities = []

            if Parser.file_exists(fpath):
                with open(file = fpath, mode = 'r')as file:
                    try:
                        data = json.load(file)

                        for name, details in data.items():

                            personality = Personality(
                                name = name,
                                tone = details["tone"],
                                gender = details["gender"],
                                adapter_path = details["adapter_path"],
                                dataset_path = details["dataset_path"],
                                base_models = details["base_models"]
                            )
                            personalities.append(personality)
                    except Exception as e:
                        raise e

                    file.close()
            return personalities
                