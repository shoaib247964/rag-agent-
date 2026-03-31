import importlib.util
import sys
from pathlib import Path

APP_PATH = Path(__file__).with_name("app (3).py")

spec = importlib.util.spec_from_file_location("sunmarke_streamlit_app", APP_PATH)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Cannot load Streamlit app file: {APP_PATH}")

module = importlib.util.module_from_spec(spec)
sys.modules["sunmarke_streamlit_app"] = module
spec.loader.exec_module(module)

main = module.main


if __name__ == "__main__":
    main()
