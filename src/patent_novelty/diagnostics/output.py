"""Plain-text display helper for diagnostic scripts."""


def display(*objects):
    for obj in objects:
        print(obj.to_string() if hasattr(obj, "to_string") else obj)
