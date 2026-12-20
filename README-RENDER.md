# EditGlow on Render — fresh testing installation

Prepared for admin **nourhamad001@gmail.com**. This is a deployment candidate,
not a claim that every feature or real provider has passed testing. Read
TEST-RESULTS.md before inviting testers.

## 1. Extract this package into a new folder

Use Windows Extract All on EditGlow-Render-Deployment.zip. Find the inner
EditGlow-Render folder: it must contain Dockerfile, requirements-render.txt,
reelforge, filming-assistant and deploy. Do not overwrite your working laptop
projects. Both backends and your existing Android APK are included.

No old accounts, recordings, reels, jobs, session data, virtual environments,
backups or real API keys are included. New persistent storage starts empty;
startup creates only your new admin and 10 initial credits. You can grant test
credits through the existing admin interface. This does not grant free provider
usage: Anthropic, Groq, Speechify and Higgsfield retain their own billing/quotas.

## 2. Put this folder in a PRIVATE GitHub repository

Use GitHub Desktop if preferred: add the inner EditGlow-Render folder as a local
repository (create a repository there if prompted), commit, Publish repository,
and keep **Keep this code private** selected. Publish the extracted folder,
not this ZIP. The APK exceeds GitHub's browser-upload file size limit; use
GitHub Desktop or Git push to include it. It is below Git's regular 100 MiB
per-file limit.

Alternatively, create an empty private repository on GitHub, without adding a
README, and open PowerShell in the inner EditGlow-Render folder. Run each line:

```powershell
git init
git add .
git commit -m "Prepare EditGlow Render pilot"
git branch -M main
$repoUrl = Read-Host "Paste the HTTPS URL of your new private GitHub repository"
git remote add origin $repoUrl
git push -u origin main
```

No .env needs creating locally. Never commit API credentials or your original
project ZIPs. This deployment package is separate from your old installations.

## 3. Create the Render service

Open https://dashboard.render.com and sign in. Choose **New > Web Service**,
connect GitHub and select the new private repository.

Use these settings:

| Field | Value |
| --- | --- |
| Name | editglow-testing (or another available name) |
| Branch | main |
| Language/runtime | Docker |
| Root directory | Leave empty if Dockerfile is at repository root |
| Dockerfile path | ./Dockerfile |
| Docker build context | Repository root / . |
| Docker command | Leave empty (Dockerfile starts both backends) |
| Health check path | /healthz |
| Instances | 1 |

Choose a paid compute instance and add a new persistent disk mounted at `/data`.
For an initial pilot with local speech models and video rendering, budget for
**at least 8 GB RAM as a starting point**, then measure the real workload and
adjust. This is a capacity estimate, not a measured guarantee. The smallest
free/512 MB instance is unsuitable for this configuration. Start with 10 GB disk
for a small pilot and monitor usage; video storage needs can grow quickly.
Confirm Render's displayed prices with Cynthia before starting the paid service.
Do not attach a disk that already contains another EditGlow database.

The app uses SQLite on the disk, not a separate Render Postgres database.
The disk preserves accounts, reels and camera sessions between restarts.
Only run one instance/one Python worker in this pilot. Maintain backups of `/data`.

## 4. Add private environment variables BEFORE the first deployment

In the service creation Environment section, enter these individually:

| Name | Value |
| --- | --- |
| REELFORGE_ADMIN_EMAIL | nourhamad001@gmail.com |
| EDITGLOW_BOOTSTRAP_PASSWORD | Choose a new private password, at least 12 characters |
| ANTHROPIC_API_KEY | Your existing Anthropic key |
| GROQ_API_KEY | Your existing Groq key |
| SPEECHIFY_API_KEY | Your existing Speechify key |
| REELFORGE_DATA | /data |
| SESSIONS_DIR | /data/guided-sessions |
| ASR_PROVIDER | groq |
| REELFORGE_CLOUD_ASR | 1 |
| REELFORGE_ALLOW_UNVERIFIED | 0 |
| REELFORGE_COOKIE_SECURE | 1 |

If you use Higgsfield image/video generation, also enter `HF_API_KEY_ID` and
`HF_API_KEY_SECRET` from your existing configuration. Do not replace working keys.
Other optional providers remain in the source; set their existing credentials
and non-secret configuration when needed. Payments are not configured by default
for this pilot. Do not enable live payments merely to test editing.

The existing non-secret filming/model/timing settings were copied into
`deploy/runtime-defaults.json`. Render environment values override them. Local
Windows model paths were deliberately omitted. Speech models for the editor
are downloaded at Docker build time. The Filming Assistant uses Groq as before;
its local faster-whisper fallback can download its model on first fallback and
stores cache under `/data/model-cache`. That first fallback can be slow and
requires additional memory/disk. The speech/countdown/review frontend and backend
logic from your upload were not replaced with an older version.

**No need to type the public URL yet.** The startup script reads Render's
`RENDER_EXTERNAL_URL` and configures both `REELFORGE_PUBLIC_URL` and
`REELFORGE_MOBILE_ORIGIN` to that HTTPS origin automatically. If you later add
a custom domain, set BOTH variables explicitly to its same HTTPS origin.
Do not use your old Cloudflare or ngrok address.

Email/password sign-up for additional testers and password reset require your
SMTP settings (`SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_FROM`,
`SMTP_PASSWORD`; preserve provider-specific TLS settings), or configure the
existing Google/Microsoft sign-in integration and update its authorized redirect
URIs to the new Render hostname. The initial owner account can log in without
SMTP because it is provisioned privately by the Render account owner. Public
unverified sign-up is not enabled. Never paste keys or passwords into chat.

## 5. Deploy

Click **Deploy Web Service**. First build downloads Python libraries and large
speech models; allow it to finish. It can take much longer than later updates.

Expected logs include:

- Created the first admin in new storage. No old reels or accounts were imported.
- Loaded 0 session(s) from disk. (first fresh launch only)
- Application startup complete.

An existing admin is retained on subsequent starts. Startup never resets its
password, balance or videos. If the disk already contains other accounts, the
bootstrap refuses to silently add a replacement owner. If `/data` is not writable,
check persistent-disk mount/ownership. Do not solve a permissions error by
removing the disk or deleting the database.

## 6. Log in and connect the phones

Open the HTTPS address Render displays. Log in as `nourhamad001@gmail.com` using
the password you entered in Render. No existing reels should appear.

After first successful login, remove `EDITGLOW_BOOTSTRAP_PASSWORD` from Render's
environment and save/redeploy. The existing admin password is retained. Keep a
private password record and configure email recovery.

In the installed EditGlow Android app, enter this same Render HTTPS address in
Server settings. No Expo Go or Metro is needed for the installed APK. For a new
Android installation, visit:

`https://YOUR-RENDER-HOST/download/android`

The website's Get the app button and QR code use the current server address.
Android may request permission to install from your browser. The APK itself was
not rebuilt; its existing server selector connects to Render. Native app updates
still require a new APK or an intentionally configured update mechanism.

## 7. Check the pilot before sharing

1. Confirm login and empty saved reels.
2. Make a short plan and play the voice guide.
3. Allow camera and microphone and record a short spoken clip on a real phone.
4. Check recording start, periodic/pause review and retry behavior.
5. Save, then reload and confirm saved footage remains.
6. Use Edit in EditGlow / Use in Create, render a short edit, and play audio/video.
7. Download the MP4 and APK; test another account cannot read your footage.
8. Restart the Render service and confirm the account and saved video remain.
9. Watch Render memory/CPU, build logs and provider quotas during these tests.

See TEST-RESULTS.md: seven older review/countdown tests currently fail, so this
package must not be described as fully validated. Docker build, real provider
calls and phone permission/playback tests still need the actual deployment.

Official references (checked 20 December 2026):
- https://render.com/docs/docker
- https://render.com/docs/disks
- https://render.com/docs/configure-environment-variables
- https://render.com/docs/environment-variables
