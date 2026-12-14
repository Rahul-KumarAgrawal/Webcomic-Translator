# ☁️ Cloud Deployment Guide

This project features a **Decoupled Architecture**. This means you can host the website interface on the cloud (Vercel) so you can access it from your phone or laptop anywhere in the world, while all the heavy AI processing is securely tunneled back to your local PC's graphics card.

This guide explains how a **new user** can set up their own personal Cloud Deployment from scratch.

---

## 📋 Prerequisites
Before you begin, ensure you have:
1. **Node.js** installed on your PC (Download from [nodejs.org](https://nodejs.org/)).
2. A free [Vercel](https://vercel.com/) account.
3. A free [ngrok](https://ngrok.com/) account.

---

## Step 1: Claim a Static Ngrok Domain
We use **ngrok** to create a secure tunnel from the public internet directly to your local Flask backend.

1. Sign up/log in at the [ngrok dashboard](https://dashboard.ngrok.com/).
2. Go to **Cloud Edge -> Domains** in the left sidebar.
3. Click **"Create Domain"** or claim your free static domain (e.g., `your-name.ngrok-free.dev`).
4. On your local PC, open a command prompt and authenticate ngrok using your token (found in your dashboard):
   ```bash
   npx ngrok config add-authtoken <YOUR_AUTH_TOKEN>
   ```
5. Open the `run_web.bat` file in a text editor.
6. Find the line that starts the ngrok tunnel (around line 32) and replace the domain with your new domain:
   ```bat
   start "ngrok Tunnel" cmd /k "npx ngrok http 5000 --domain=your-name.ngrok-free.dev"
   ```

---

## Step 2: Connect & Deploy to Vercel
You can run the 1-click wizard **`deploy\deploy_cloud.bat`** (which calls `scripts/deploy_cloud.py`) to automatically:
1. Update `run_web.bat` and `config/settings.yaml` (`tunnel_url` + `tunnel_auth_token`).
2. Sync the latest `web/static` and `web/templates` files into `deploy\vercel_deploy\web`.
3. Set `TUNNEL_URL` (`https://your-name.ngrok-free.dev`) and `TUNNEL_AUTH_TOKEN` in Vercel environment variables (`production` and `preview`).
4. Deploy `deploy\vercel_deploy` to production (`npx vercel --prod --yes`).

---

## Step 4: Run and Access!
You are fully set up! Here is your daily workflow:

1. **Start the Engine:** Double-click `run_web.bat` on your PC. Leave the black command prompt windows running in the background.
2. **Access Anywhere:** Open your Vercel URL on any device (phone, tablet, work laptop).
3. **Translate:** Upload a file. The UI will instantly beam the file securely to your PC at home, process it using your GPU, stream the live progress bar to your phone, and let you download the translated `.cbz` file directly!

---

## 💡 Alternative: Cloudflare Tunnels
If you run into ngrok free-tier limits, you can use **Cloudflare Tunnels**. 

*Note: Free Cloudflare Quick Tunnels change their URL every time you restart them. To use Cloudflare permanently, you must own a custom domain and set up a named tunnel.*

1. Install Cloudflare: `npm install -g cloudflared`
2. Authenticate: `cloudflared tunnel login`
3. Create a tunnel: `cloudflared tunnel create manga-translator`
4. Route it to your local port 5000 and attach it to your domain.
5. Update `main.js` with your new Cloudflare URL and redeploy to Vercel!
