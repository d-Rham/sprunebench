import os
import yaml


def parse_registry(reg_path):
    """Parses yaml registry file for model/dataset information"""

    if not (os.path.exists(reg_path) or (os.path.splitext(reg_file)[-1] == ".yaml")):
        raise ValueError(f"Error: {reg_path} does not exist or is not a yaml file")
    reg = yaml.safe_load(open(reg_path))
    if "models" not in reg:
        raise BaseException("registry YAML file does not contain model or dataset information")
    return reg

def parse_config(config_path):
    """Parses yaml registry file for model/dataset information"""

    if not (os.path.exists(config_path) or (os.path.splitext(config_file)[-1] == ".yaml")):
        raise ValueError(f"Error: {config_path} does not exist or is not a yaml file")
    config = yaml.safe_load(open(config_path))
    return config

