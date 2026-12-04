import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEPLOY_DIR = os.path.join(ROOT, "deploy", "vercel_deploy")

os.makedirs(DEPLOY_DIR, exist_ok=True)
for sub in ("web", "config"):
    target = os.path.join(DEPLOY_DIR, sub)
    if os.path.exists(target):
        shutil.rmtree(target)

# 1. Copy web folder
shutil.copytree(os.path.join(ROOT, "web"), os.path.join(DEPLOY_DIR, "web"), ignore=shutil.ignore_patterns("sessions", "__pycache__"))

# 2. Copy vercel.json
vercel_json_src = os.path.join(ROOT, "deploy", "vercel.json")
if not os.path.exists(vercel_json_src):
    vercel_json_src = os.path.join(ROOT, "vercel.json")
shutil.copy2(vercel_json_src, os.path.join(DEPLOY_DIR, "vercel.json"))

# 3. Copy config folder (only yaml settings)
os.makedirs(os.path.join(DEPLOY_DIR, "config"), exist_ok=True)
shutil.copy2(os.path.join(ROOT, "config", "settings.yaml"), os.path.join(DEPLOY_DIR, "config", "settings.yaml"))

print("SUCCESS: Clean deploy/vercel_deploy folder prepared with only web files!")
