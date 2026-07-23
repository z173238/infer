import os


def merge_from_python_file(config, file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Config file not found: {file_path}")
    with open(file_path, "r") as f:
        content = f.read()
    lines = content.split("\n")
    filtered_lines = []
    for line in lines:
        if "import _CN as cfg" in line or "from multi_model_registration.plugins.matchanything_roma.model.src.config" in line:
            continue
        filtered_lines.append(line)
    code_to_exec = "\n".join(filtered_lines)
    local_scope = {"cfg": config}
    try:
        exec(code_to_exec, {}, local_scope)
        print(f"[Config] Successfully merged python config: {file_path}")
    except Exception as e:
        print(f"[Config Error] Failed to execute {file_path}: {e}")
        raise e
