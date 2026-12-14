import os
import re
import secrets
import shutil
import subprocess
import sys

import yaml


def prompt_domain(default_domain: str = ""):
    print("\n" + "=" * 54)
    print(" ☁️  CBZ Translator - Cloud Deployment Wizard ")
    print("=" * 54)
    print("\nEnter your static ngrok domain (e.g., cod-concave-glucose.ngrok-free.dev).")
    print("Do NOT include 'https://' or trailing slashes.")
    prompt_lbl = f"\nNgrok Domain [{default_domain}]: " if default_domain else "\nNgrok Domain: "
    domain = input(prompt_lbl).strip() or default_domain
    domain = domain.replace("https://", "").replace("http://", "").split("/")[0]
    if not domain or "ngrok" not in domain:
        print("\n[!] Warning: This doesn't look like a standard ngrok domain.")
        confirm = input(f"Are you sure you want to use '{domain}'? (y/n): ")
        if confirm.lower() != "y":
            sys.exit(1)
    return domain


def update_file(filepath: str, pattern: str, replacement: str, success_msg: str) -> bool:
    if not os.path.exists(filepath):
        print(f"[!] Error: Could not find {filepath}")
        return False
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()
    new_content, count = re.subn(pattern, replacement, content)
    if count > 0:
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(new_content)
        print(f"[OK] {success_msg}")
        return True
    print(f"[!] Already up to date or pattern missing in {filepath}")
    return False


def sync_vercel_assets(root_dir: str, vercel_dir: str) -> None:
    """Mirror local web/static and web/templates into deploy/vercel_deploy/web."""
    for sub in ("static", "templates"):
        src_dir = os.path.join(root_dir, "web", sub)
        dst_dir = os.path.join(vercel_dir, "web", sub)
        os.makedirs(dst_dir, exist_ok=True)
        for fname in os.listdir(src_dir):
            src_f = os.path.join(src_dir, fname)
            dst_f = os.path.join(dst_dir, fname)
            if os.path.isfile(src_f):
                shutil.copy2(src_f, dst_f)
    print("[OK] Synced web/static and web/templates -> deploy/vercel_deploy/web")


def update_settings_yaml(root_dir: str, backend_url: str) -> str:
    cfg_path = os.path.join(root_dir, "config", "settings.yaml")
    cfg = {}
    if os.path.exists(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    cfg["tunnel_url"] = backend_url
    if not cfg.get("tunnel_auth_token"):
        cfg["tunnel_auth_token"] = secrets.token_urlsafe(32)
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True)
    print(f"[OK] Updated config/settings.yaml tunnel_url -> {backend_url}")
    return cfg["tunnel_auth_token"]


def set_vercel_env(vercel_dir: str, name: str, value: str) -> None:
    for env in ("production", "preview"):
        subprocess.run(
            ["npx", "vercel", "env", "rm", name, env, "--yes"],
            cwd=vercel_dir,
            shell=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            ["npx", "vercel", "env", "add", name, env],
            input=value.encode("utf-8"),
            cwd=vercel_dir,
            shell=True,
            check=True,
        )
    print(f"[OK] Set Vercel env {name} (production, preview)")


def main():
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    vercel_dir = os.path.join(root_dir, "deploy", "vercel_deploy")

    cfg_path = os.path.join(root_dir, "config", "settings.yaml")
    default_domain = ""
    if os.path.exists(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            cur_url = (yaml.safe_load(f) or {}).get("tunnel_url", "")
            default_domain = cur_url.replace("https://", "").replace("http://", "").split("/")[0]

    domain = prompt_domain(default_domain=default_domain)
    backend_url = f"https://{domain}"

    print("\n[1/4] Updating run_web.bat, settings.yaml, and syncing Vercel UI...")
    update_file(
        os.path.join(root_dir, "run_web.bat"),
        r'npx ngrok http 5000 --domain=[^\s"]+',
        f"npx ngrok http 5000 --domain={domain}",
        "Updated local backend ngrok tunnel (run_web.bat)",
    )
    auth_token = update_settings_yaml(root_dir, backend_url)
    sync_vercel_assets(root_dir, vercel_dir)

    print("\n[2/4] Checking Vercel CLI authentication...")
    who = subprocess.run(["npx", "vercel", "whoami"], cwd=vercel_dir, shell=True)
    if who.returncode != 0:
        subprocess.run(["npx", "vercel", "login"], check=True, cwd=vercel_dir, shell=True)

    print("\n[3/4] Updating Vercel environment variables (TUNNEL_URL, TUNNEL_AUTH_TOKEN)...")
    set_vercel_env(vercel_dir, "TUNNEL_URL", backend_url)
    set_vercel_env(vercel_dir, "TUNNEL_AUTH_TOKEN", auth_token)

    print("\n[4/4] Deploying to Vercel Production...")
    subprocess.run(["npx", "vercel", "--prod", "--yes"], check=True, cwd=vercel_dir, shell=True)
    print("\n" + "=" * 54)
    print(" 🎉 Deployment Complete!")
    print("=" * 54)
    print(f"Backend Tunnel: {backend_url}")
    print("Leave 'run_web.bat' running on your PC so Vercel can talk to your GPU.")


if __name__ == "__main__":
    main()
