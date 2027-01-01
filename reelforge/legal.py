"""Terms of use, privacy policy and refund policy pages.

These are plain-language DRAFTS written for AI Director as it works today. They must be read by a lawyer before
the site is opened to the public. Company name, address, support email, governing law and dates come from the
environment (REELFORGE_COMPANY, REELFORGE_COMPANY_ADDRESS, REELFORGE_SUPPORT_EMAIL, REELFORGE_LAW,
REELFORGE_LEGAL_DATE). Anything missing shows as a highlighted gap, so it cannot be published by accident
without being noticed. Which outside services are named follows what is actually switched on."""
from html import escape

def _v(ctx, key, gap):
    val = (ctx.get(key) or "").strip()
    return escape(val) if val else f'<mark>[{escape(gap)}]</mark>'

CSS = """
@font-face{font-family:Bricolage;src:url(/fonts/bricolage.woff2) format("woff2");font-weight:200 800;font-display:swap}
@font-face{font-family:Figtree;src:url(/fonts/figtree-400.woff2) format("woff2");font-weight:400;font-display:swap}
@font-face{font-family:Figtree;src:url(/fonts/figtree-600.woff2) format("woff2");font-weight:600;font-display:swap}
:root{--bg:#120b1f;--card:#1b1230;--line:#2e2348;--text:#efe9fb;--soft:#b8acd3;--violet:#9b6bff;--cyan:#3ee6e0;--amber:#ffc94d}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:16px/1.65 Figtree,system-ui,sans-serif}
header{border-bottom:1px solid var(--line);padding:14px 16px}
header .in{max-width:760px;margin:auto;display:flex;align-items:center;gap:18px;flex-wrap:wrap}
.brand{font:700 20px Bricolage,system-ui;letter-spacing:-.01em;color:var(--text);text-decoration:none}
.brand span{background:linear-gradient(90deg,var(--violet),var(--cyan));-webkit-background-clip:text;background-clip:text;color:transparent}
nav{display:flex;gap:14px;flex-wrap:wrap;font-size:14px}
nav a{color:var(--soft);text-decoration:none}nav a.on{color:var(--text);border-bottom:2px solid var(--cyan)}
main{max-width:760px;margin:auto;padding:28px 16px 64px}
h1{font:700 34px/1.15 Bricolage,system-ui;margin:0 0 6px;letter-spacing:-.02em}
h2{font:650 21px/1.3 Bricolage,system-ui;margin:34px 0 8px}
.date{color:var(--soft);font-size:14px;margin-bottom:22px}
a{color:var(--cyan)}
li{margin:4px 0}
mark{background:rgba(255,201,77,.18);color:var(--amber);padding:0 4px;border-radius:4px}
.gap{border:1px solid rgba(255,201,77,.45);background:rgba(255,201,77,.08);border-radius:12px;padding:12px 14px;margin-bottom:22px;font-size:15px}
.box{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px 16px;margin:14px 0}
table{width:100%;border-collapse:collapse;font-size:15px;margin:10px 0}
th,td{text-align:left;vertical-align:top;padding:9px 8px;border-bottom:1px solid var(--line)}
th{color:var(--soft);font-weight:600}
@media (max-width:560px){h1{font-size:28px}table{font-size:14px}th,td{padding:7px 4px}}
"""

TITLES = {"terms": "Terms of use", "privacy": "Privacy policy", "refunds": "Refund policy"}

def page(kind, ctx):
    body = {"terms": terms, "privacy": privacy, "refunds": refunds}[kind](ctx)
    missing = [k for k in ("company", "email", "address", "updated") if not (ctx.get(k) or "").strip()]
    note = ('<div class="gap">Some details on this page are not filled in yet (highlighted below). '
            'They are set on the server before the site opens to the public.</div>') if missing else ""
    nav = "".join(f'<a href="/{k}" class="{"on" if k == kind else ""}">{t}</a>' for k, t in TITLES.items())
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{TITLES[kind]} · AI Director</title>
<style>{CSS}</style></head><body>
<header><div class="in"><a class="brand" href="/">Edit<span>Glow</span></a><nav>{nav}</nav></div></header>
<main><h1>{TITLES[kind]}</h1><div class="date">Last updated: {_v(ctx, "updated", "date")}</div>{note}{body}</main>
</body></html>"""

def _who(ctx):
    return f'{_v(ctx, "company", "company legal name")}, {_v(ctx, "address", "registered address")}'

def _mail(ctx):
    e = (ctx.get("email") or "").strip()
    return f'<a href="mailto:{escape(e)}">{escape(e)}</a>' if e else '<mark>[support email]</mark>'

def terms(ctx):
    company, mail = _v(ctx, "company", "company legal name"), _mail(ctx)
    keep = ctx.get("keep_days") or 0
    welcome = (f"<li>New accounts get {int(ctx['free_credits'])} welcome credits, once per email address.</li>"
               if ctx.get("free_credits") else "")
    kept = (f"<p>We keep recordings, uploads, library items and finished reels for {keep} days after they are made, "
            "then delete them for good. Download anything you want to keep.</p>") if keep else ""
    return f"""
<p>These terms are the agreement between you and {company} ("we", "us"), which runs AI Director on this website.
By creating an account or using AI Director you accept them. If you do not agree, please do not use the service.</p>

<h2>1. Who can use AI Director</h2>
<p>You need to be at least 18, or the age of majority where you live if that is higher. If you use AI Director for a
company or a client, you confirm you are allowed to accept these terms for them. Keep your sign-in details to
yourself: you are responsible for what happens in your account.</p>

<h2>2. Credits</h2>
<ul>
<li>AI Director works with credits. Before each edit you see its price in credits, based on the length of the
recording, its language and the extras you pick. That amount is set aside when the edit starts. When it
finishes, we charge what was actually done and give the rest back straight away.</li>
<li>If an edit fails, every credit it set aside comes back to you.</li>
<li>Credits have no cash value. They cannot be sold, transferred or swapped for money, and they only work on EditGlow.</li>
<li>Credits do not expire while your account is open. If we ever decide that newly bought credits should expire,
we will say so clearly before you buy them.</li>
{welcome}
</ul>

<h2>3. Payments</h2>
<p>Our order process is conducted by our online reseller Paddle.com. Paddle.com is the Merchant of Record for all
our orders. Paddle provides all customer service inquiries and handles returns. When you pay, you also accept
<a href="https://www.paddle.com/legal/checkout-buyer-terms" rel="noopener">Paddle's buyer terms</a>.
Card and payment details go to Paddle; we never see or store them. The price in money, including any tax, is
shown at checkout.</p>
<p>A monthly plan renews each month and adds its credits each time it is paid, until you cancel. You can cancel at
any time with the link in your Paddle receipt email. The plan then stops at the end of the month you already
paid for. Refunds are covered by our <a href="/refunds">refund policy</a>.</p>

<h2>4. Your recordings and reels</h2>
<p>What you upload stays yours: your recordings, pictures and reference reels, and the reels AI Director makes from
them. You allow us to store and process that material only as far as needed to run AI Director for you, which
means transcribing it, editing it, making the pictures and clips you ask for, and showing it back to you. We do
not publish your material and we do not use it to train AI models.</p>
<p>You confirm you have the rights to everything you upload, including any music in it and the consent of the
people who appear in it. A reference reel is only studied for its style (pace, caption look, colours); its
content is not copied into your reel.</p>
{kept}

<h2>5. AI features</h2>
<p>Some features use AI: choosing the opening line, planning b-roll, changing a reel from a written request, and
making pictures and clips. AI gets things wrong sometimes. A generated picture or clip may contain mistakes, or
may look like something that already exists. Watch every reel before you publish it. You are responsible for
what you publish.</p>
<p>To the extent we hold any rights in what the AI features make for you, we pass them to you. Laws on who owns
AI-generated material differ from country to country and are still changing.</p>

<h2>6. What you must not do</h2>
<ul>
<li>Upload or make anything illegal, or anything that sexualises minors.</li>
<li>Make a real person appear to say or do something they did not, without their consent.</li>
<li>Harass, threaten or spread hate against anyone.</li>
<li>Use material that infringes someone else's copyright, trademark or privacy.</li>
<li>Use AI Director for spam, scams or misleading people.</li>
<li>Try to break, probe, overload or scrape the service, or get around credits and limits.</li>
<li>Resell access to AI Director or share one account between several people.</li>
</ul>

<h2>7. Reporting content</h2>
<p>If you believe something made with AI Director infringes your rights, write to {mail} with the details and a way
to reach you. We may remove content, and we close the accounts of people who infringe again and again.</p>

<h2>8. Closing an account</h2>
<p>You can delete your account at any time from the Credits page. Your reels, uploads and library are deleted at
once. Unused credits are lost, so ask for any refund you are due before deleting.</p>
<p>We may suspend or close an account that breaks these terms, is used for fraud, puts the service or other people
at risk, or is left below zero credits after a refund or chargeback. If we close an account without such a
reason, we refund the paid credits that were not used.</p>

<h2>9. The service</h2>
<p>AI Director is a young product. We work to keep it running and accurate, but we cannot promise it will always be
available, fast or free of errors, and features may change. Keep your own copy of your original recordings.</p>

<h2>10. Liability</h2>
<p>Nothing in these terms limits any liability that the law does not allow to be limited. Apart from that, we are
not liable for indirect losses such as lost profits, lost followers or missed opportunities, and our total
liability for any claim is limited to what you paid us in the 12 months before the claim.</p>

<h2>11. Changes</h2>
<p>We may update these terms. If a change matters, we tell you by email or on the site before it takes effect.
Using AI Director after that means you accept the new version.</p>

<h2>12. Law</h2>
<p>These terms are governed by the laws of {_v(ctx, "law", "country")}. If you are a consumer, you keep any
protection that the law of the country where you live gives you.</p>

<h2>13. Contact</h2>
<p>{_who(ctx)}. Email: {mail}.</p>
"""

def privacy(ctx):
    company, mail = _v(ctx, "company", "company legal name"), _mail(ctx)
    keep = ctx.get("keep_days") or 0
    gen = ctx.get("generation") or ""
    gen_name = {"higgsfield": "Higgsfield", "huggingface": "Hugging Face"}.get(gen.lower(), gen.title()) if gen else ""
    sign_in = " or ".join(ctx.get("sign_in") or [])
    rows = ['<tr><td>DigitalOcean</td><td>Hosts our servers and stores all the data described here, in Frankfurt, Germany.</td></tr>']
    if ctx.get("speech_service"):
        rows.append('<tr><td>Groq</td><td>Turning speech into text for Arabic and French recordings, and finding the spoken '
                    'language when you ask us to. We send the sound of your recording only, never the picture.</td></tr>')
    if ctx.get("anthropic"):
        rows.append('<tr><td>Anthropic</td><td>When you use an AI feature (hooks and visuals, which are on by default and can be '
                    'switched off per reel: choosing the opening line, writing the title and rehook lines, choosing and writing the '
                    'visuals; finding lines you said twice so only the last take is kept, on every edit; drafting your '
                    'directions, suggesting changes, writing your post caption, changing a reel from a written request, '
                    'finding the edits you say out loud when you switch that on), we send the '
                    'text of your transcript, your request and the written parts of your brand profile (name, handle, tone, audience, '
                    'likes, things to avoid, call to action, hashtags). Never the video, the audio or your logo.</td></tr>')
    if gen_name:
        rows.append(f'<tr><td>{escape(gen_name)}</td><td>When a picture or clip is generated, we send the description (prompt) '
                    'and, if you asked to change or animate a picture, that picture.</td></tr>')
    rows.append('<tr><td>Paddle</td><td>Takes payments, handles tax, invoices and refunds as our Merchant of Record. '
                'Paddle also has its own <a href="https://www.paddle.com/legal/privacy" rel="noopener">privacy policy</a>.</td></tr>')
    if ctx.get("email_on"):
        who = escape(ctx.get("mail_provider") or "") or "Our email delivery provider"
        rows.append(f'<tr><td>{who}</td><td>Delivers account emails (confirming your address, resetting your password).</td></tr>')
    if sign_in:
        rows.append(f'<tr><td>{escape(sign_in)}</td><td>Only if you choose to sign in with them. They tell us your email '
                    'address and an account ID.</td></tr>')
    rows.append('<tr><td>Advisers and authorities</td><td>Our accountants or lawyers when needed, and public authorities '
                'when the law requires it.</td></tr>')
    speech = ("<p>English speech is turned into text on our own server. Arabic and French speech, and finding the spoken "
              "language, go to Groq (see below): we send the sound only, never the picture. If Groq cannot be reached, "
              "our own server does it instead.</p>") if ctx.get("speech_service") else \
             "<p>Transcription runs on our own server: your audio is not sent to an outside speech service.</p>"
    speech += ("<p>Checking the picture for blur, movement or moments where you look away runs on our own server; "
               "the video is not sent anywhere for it. So do the other picture steps: finding where your hands are and "
               "the gestures you make (so writing stays off them and an effect can land on your snap or pointing hand), "
               "measuring your skin colour for the natural colour correction, and, if you switch on cut-out effects, "
               "separating you from the background. What these steps keep is only what the edit needs: the position of "
               "your hands and face in the frame, saved with that reel and deleted with it. We do not build a face or "
               "body profile and we do not use these steps to recognise who you are.</p>")
    kept = (f"<li><b>Recordings, uploads, transcripts, library items and finished reels:</b> deleted automatically {keep} days "
            "after they are made, or straight away when you delete your account. A short cost summary of each reel "
            "(credits charged, length, generation used) stays with our accounting records, with no words or pictures in it.</li>"
            if keep else
            "<li><b>Recordings, uploads, transcripts, library items and finished reels:</b> until you delete your account.</li>")
    return f"""
<p>This policy explains what AI Director collects, why, who else handles it, how long we keep it, and what you can do
about it. We have tried to keep it short and plain.</p>

<h2>Who is responsible</h2>
<p>{_who(ctx)} runs AI Director and is responsible for your personal data (the "controller"). For anything about
your data, write to {mail}.</p>

<h2>What we collect</h2>
<ul>
<li><b>Account:</b> your email address; your password in protected (hashed) form, or the account ID Google or
Microsoft gives us if you sign in with them; whether you confirmed your email; when you joined.</li>
<li><b>What you upload and make:</b> recordings, reference reels and links, pictures, your written requests, the
transcripts made from your recordings, generated pictures and clips, and finished reels. Recordings show your face
and carry your voice.</li>
<li><b>Your brand profile, if you fill it in:</b> your name or business name, handle, logo, colours, default settings
and the notes you write about your tone, audience and taste. It is used to style your reels and to guide the AI.</li>
<li><b>Credits and payments:</b> your credit history, your monthly plan and its status, and Paddle's references and
amounts for your payments and refunds.</li>
<li><b>Technical:</b> one sign-in cookie, and server logs that record IP addresses and the pages requested. Failed
sign-in attempts are counted per email and IP address, in memory only, to stop password guessing.</li>
</ul>
{speech}

<h2>Why we use it</h2>
<table><tr><th>Purpose</th><th>Legal basis</th></tr>
<tr><td>Running your account and making your reels</td><td>Our agreement with you</td></tr>
<tr><td>Payments, invoices and accounting records</td><td>Our agreement with you, and our legal duties</td></tr>
<tr><td>Security, preventing fraud and abuse (for example giving welcome credits only once per address)</td><td>Our legitimate interest in a safe service</td></tr>
<tr><td>Account emails such as confirmation and password reset</td><td>Our agreement with you</td></tr>
</table>
<p>We do not sell your data, we do not show ads, and we do not use tracking or analytics tools. We do not use your
material to train AI models.</p>

<h2>Who else handles it</h2>
<table><tr><th>Service</th><th>What for</th></tr>{"".join(rows)}</table>
<p>Our servers are in Germany. Some of the services above may process data in other countries, including the
United States. Where the law asks for it, we rely on safeguards such as those services' data processing terms.</p>

<h2>How long we keep it</h2>
<ul>
{kept}
<li><b>Your account and brand profile:</b> until you delete them. You can remove your logo at any time on the My brand page.</li>
<li><b>A video uploaded for an AI draft and not edited:</b> deleted after one day.</li>
<li><b>After you delete your account:</b> credit and payment records stay for as long as tax and accounting law
requires, linked to an anonymous placeholder instead of your email. We also keep a one-way code made from your email
address (it cannot be turned back into the address) so welcome credits are not given to the same address twice.</li>
<li><b>Server logs:</b> kept in small files that overwrite themselves as new entries come in.</li>
<li><b>Sign-in sessions:</b> up to 30 days, or until you sign out.</li>
</ul>

<h2>Your choices and rights</h2>
<ul>
<li><b>See and download your data:</b> use "Download my data" on the Credits page.</li>
<li><b>Delete your account:</b> use "Delete my account" on the Credits page. It takes effect at once.</li>
<li><b>Correct something, object to a use, or ask a question:</b> write to {mail}. We reply within 30 days.</li>
<li><b>Complain:</b> you can also contact the data protection authority in your country.</li>
</ul>

<h2>Security</h2>
<p>The site runs over HTTPS. Passwords are stored only in hashed form, the sign-in cookie cannot be read by
scripts, and access to the server is limited. No system is perfectly secure, so if you find a problem, please tell
us at {mail}.</p>

<h2>Cookies</h2>
<p>AI Director sets one cookie, <code>rf_session</code>, to keep you signed in. The site cannot work without it, so
there is no cookie banner. There are no advertising or analytics cookies. Paddle's checkout window may set its own
cookies when you pay.</p>

<h2>Age</h2>
<p>AI Director is not meant for anyone under 18, and we do not knowingly collect data about children.</p>

<h2>Changes</h2>
<p>When this policy changes, the date at the top changes too. If the change matters, we also tell you by email.</p>
"""

def refunds(ctx):
    mail, days = _mail(ctx), int(ctx.get("refund_days") or 14)
    return f"""
<p>AI Director is run by {_v(ctx, "company", "company legal name")}. Payments are handled by Paddle.com, our Merchant
of Record. This policy explains when you can get your money back. It works alongside <a href="https://www.paddle.com/legal/refund-policy" rel="noopener">Paddle's
refund policy</a> and any rights the law in your country gives you.</p>

<h2>Changed your mind</h2>
<p>Ask within {days} days of a payment for a credit pack or a monthly plan. If your credit balance still holds all
the credits that payment added, you get the whole payment back. If it holds fewer, you get back the matching part
of the payment.</p>

<h2>Monthly plans</h2>
<p>You can cancel a monthly plan at any time with the link in your Paddle receipt email. It stays active until the
end of the month you paid for, and you keep the credits it added. Cancelling stops future payments, and the rule
above still applies to your latest payment.</p>

<h2>Edits that go wrong</h2>
<div class="box">You never need to ask for these. If an edit fails, every credit it set aside comes back to your
balance automatically. If an edit costs less than its quote, the difference comes back as soon as it finishes.</div>
<p>If a reel finished but came out broken because of a fault on our side, write to {mail} within {days} days and we
will return the credits for that edit.</p>

<h2>How to ask</h2>
<p>Go to <a href="https://paddle.net" rel="noopener">paddle.net</a> and look up your order with the email you paid
with, or write to {mail} with your receipt number. Approved refunds go back to the payment method you used; Paddle
aims to send them within 14 days of approval, and your bank may take a few more days to show it.</p>

<h2>After a refund</h2>
<p>When a refund is approved, the credits it covers are taken off your balance automatically. If you start a
chargeback with your bank instead of asking us, the credits from that payment are removed and new edits pause
until it is settled. Please write to us first, it is usually faster.</p>
"""
