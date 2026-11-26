import os
import sys
import importlib.util

# Suppress deprecation notices for clean terminal and API logs
import warnings
warnings.filterwarnings("ignore")
try:
    from langchain_core._api import LangChainDeprecationWarning
    warnings.filterwarnings("ignore", category=LangChainDeprecationWarning)
except ImportError:
    pass

# Dynamically locate and import 002-15OCT2026/server.py
current_dir = os.path.dirname(os.path.abspath(__file__))
target_file = os.path.join(current_dir, "002-15OCT2026", "server.py")

if not os.path.exists(target_file):
    raise FileNotFoundError(f"Server script not found at {target_file}")

spec = importlib.util.spec_from_file_location("server_impl", target_file)
server_mod = importlib.util.module_from_spec(spec)
sys.modules["server_impl"] = server_mod
spec.loader.exec_module(server_mod)

# Expose app for uvicorn (e.g. uvicorn server:app --reload)
app = server_mod.app

if __name__ == "__main__":
    import uvicorn
    print("=" * 60)
    print("🚀 Starting FastAPI RAG Server on http://0.0.0.0:8000")
    print("📡 Endpoint: POST /ask")
    print("🌐 CORS: Enabled for all origins (*)")
    print("📚 Interactive Docs: http://localhost:8000/docs")
    print("=" * 60)
    uvicorn.run(app, host="0.0.0.0", port=8000)
