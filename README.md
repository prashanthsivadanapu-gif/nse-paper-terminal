# NSE Top 50 Live Paper Portfolio & Auto-Execution Terminal

Self-updating GitHub Pages dashboard powered by a 30-minute GitHub Actions NSE data pipeline **plus** a one-click **Refresh NSE Now** button that runs the exact same workflow on demand.

## Quick Deploy (5 Steps)
1. **Create a GitHub repository** (public or private with Pages enabled) and push all files in this folder to the `main` branch.
2. **Enable GitHub Pages:** Go to **Settings → Pages → Source: Deploy from a branch**, select `main` and `/ (root)`, then click **Save**.
3. **Enable Workflow Write Access:** Go to **Settings → Actions → General → Workflow permissions**, select **Read and write permissions**, and save.
4. **Trigger First Live Refresh:** Open the **Actions** tab → **Refresh NSE Top 50 Data (Every 30m)** → **Run workflow**. Thereafter, it runs automatically every 30 minutes during NSE hours (09:15–15:45 IST, Mon–Fri), updating `data/nse_data.json` for your live site.
5. **Enable the On-Demand "Refresh NSE Now" Button (Optional):**
   - Go to **GitHub → Settings → Developer settings → Personal access tokens → Fine-grained tokens → Generate new token**.
   - Under **Repository access**, select only this repo.
   - Under **Repository permissions → Actions**, choose **Read and write** (add **Contents: Read-only** if the repo is private).
   - Open your live GitHub Pages site → **Rules & Settings** → **On-Demand GitHub Actions Trigger**, enter `owner/repo` and paste the token, then click **Save GitHub Trigger**.
   - The token is stored **only** in your browser's `localStorage` — never committed to GitHub. Clicking **Refresh NSE Now** immediately runs `update-nse-data.yml` (`scripts/fetch_nse_data.py`), waits for it to finish (~30–60s), and loads the newly committed `data/nse_data.json` straight into the dashboard.
