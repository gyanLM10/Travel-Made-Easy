import datetime
import json
import os

import httpx
import streamlit as st

# Must be the very first Streamlit command
st.set_page_config(
    page_title="🌍 Travel Made Easy",
    page_icon="🌍",
    layout="centered",
    initial_sidebar_state="expanded",
)


def _get_backend_api_url() -> str:
    url = os.getenv("BACKEND_API_URL", "")
    if not url:
        try:
            url = st.secrets.get("BACKEND_API_URL", "")
        except Exception:
            url = ""
    return str(url).rstrip("/")


BACKEND_API_URL = _get_backend_api_url()


# ── Backend Helpers (FastAPI + SSE with Local Fallback) ───────────────────────

def submit_and_stream_via_api(question: str, user_id: str, force_refresh: bool = False) -> dict:
    """Submit trip to FastAPI (202 Accepted) and stream progress over SSE."""
    with httpx.Client(timeout=180.0) as client:
        with st.status("🚀 Connecting to backend & queueing trip...", expanded=True) as status_box:
            resp = client.post(
                f"{BACKEND_API_URL}/api/v1/trips",
                json={"query": question, "user_id": user_id, "force_refresh": force_refresh},
            )
            if resp.status_code == 429:
                retry_after = resp.headers.get("Retry-After", "60")
                raise RuntimeError(f"Rate limit exceeded. Try again in {retry_after}s.")
            resp.raise_for_status()
            trip = resp.json()
            trip_id = trip["id"]

            status_box.update(
                label=f"Trip queued (`{trip_id[:8]}`) — streaming live progress...",
                state="running",
            )
            with client.stream("GET", f"{BACKEND_API_URL}/api/v1/trips/{trip_id}/stream") as stream:
                for line in stream.iter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    event = json.loads(line.removeprefix("data:").strip())
                    stage = event.get("stage", "")
                    msg = event.get("message", stage)
                    st.write(f"**[{stage.upper()}]** {msg}")
                    if stage == "completed":
                        status_box.update(label="✅ Travel plan ready!", state="complete", expanded=False)
                        break
                    if stage == "failed":
                        status_box.update(label="❌ Trip planning failed", state="error")
                        break

        final_resp = client.get(f"{BACKEND_API_URL}/api/v1/trips/{trip_id}")
        final_resp.raise_for_status()
        return final_resp.json()


def get_travel_plan_local(question: str) -> dict:
    """Local fallback when BACKEND_API_URL is not configured."""
    try:
        from travel_agent import get_travel_plan
        from utils.response_validator import validate

        plan = get_travel_plan(question)
        validation = validate(question=question, plan=plan)
        return {
            "id": None,
            "markdown_plan": plan,
            "validation_report": validation,
            "cache_hit": False,
            "provider_used": "openai",
            "share_slug": None,
        }
    except Exception as exc:
        return {
            "id": None,
            "markdown_plan": f"Error: Unable to initialize travel planner backend. Details: {exc}",
            "validation_report": {
                "confidence_score": -1,
                "trustworthy": True,
                "uncertain_claims": [],
                "verified_by_tools": [],
                "summary": "Trustworthiness check unavailable.",
            },
            "cache_hit": False,
            "provider_used": None,
            "share_slug": None,
        }


def transcribe_audio(uploaded_file) -> str:
    if BACKEND_API_URL:
        with httpx.Client(timeout=90.0) as client:
            resp = client.post(
                f"{BACKEND_API_URL}/api/v1/transcribe",
                files={"file": (uploaded_file.name, uploaded_file.getvalue())},
            )
            resp.raise_for_status()
            return resp.json()["text"]
    from utils.speech_to_text import transcribe_audio as run_transcription

    return run_transcription(uploaded_file)


def render_plan(trip_data: dict, source_label: str = "") -> None:
    """Renders the travel plan, metadata badges, export buttons, and trustworthiness panel."""
    plan = trip_data.get("markdown_plan") or ""
    validation = trip_data.get("validation_report") or {}
    score = validation.get("confidence_score", -1)
    uncertain = validation.get("uncertain_claims", [])
    verified = validation.get("verified_by_tools", [])
    summary = validation.get("summary", "")

    title = f"🌍 AI Travel Plan{f' ({source_label})' if source_label else ''}"
    meta_parts = [f"**Generated:** {datetime.datetime.now().strftime('%Y-%m-%d at %H:%M')}"]
    if trip_data.get("provider_used"):
        meta_parts.append(f"**Provider:** `{trip_data['provider_used']}`")
    if trip_data.get("cache_hit"):
        meta_parts.append("⚡ **Served from Redis Cache**")
    if trip_data.get("latency_ms"):
        meta_parts.append(f"**Latency:** `{trip_data['latency_ms']:.0f} ms`")

    st.markdown(f"# {title}\n\n" + "  |  ".join(meta_parts) + f"\n\n---\n\n{plan}\n\n---")

    # Export & Share actions (available in API mode)
    trip_id = trip_data.get("id")
    if BACKEND_API_URL and trip_id:
        c1, c2 = st.columns(2)
        with c1:
            try:
                ics_resp = httpx.get(f"{BACKEND_API_URL}/api/v1/trips/{trip_id}/export/ics", timeout=10.0)
                if ics_resp.status_code == 200:
                    st.download_button(
                        label="📅 Download Calendar (.ics)",
                        data=ics_resp.content,
                        file_name=f"trip-{trip_id[:8]}.ics",
                        mime="text/calendar",
                    )
            except Exception:
                pass
        with c2:
            if trip_data.get("share_slug"):
                st.code(f"{BACKEND_API_URL}/api/v1/share/{trip_data['share_slug']}", language=None)

    # ── Trustworthiness Panel ─────────────────────────────────────────────────
    st.divider()
    st.subheader("🔍 Trustworthiness Report")

    if score == -1 or score is None:
        st.info("ℹ️ Confidence check was unavailable for this response.")
    else:
        if score >= 80:
            st.success(f"🟢 **High Confidence — {score}/100**")
        elif score >= 50:
            st.warning(f"🟡 **Verify Before Booking — {score}/100**")
        else:
            st.error(f"🔴 **Low Confidence — {score}/100**")

        if summary:
            st.caption(f"_Critic's verdict: {summary}_")

        col1, col2 = st.columns(2)
        with col1:
            if uncertain:
                with st.expander(f"⚠️ {len(uncertain)} claim(s) to verify", expanded=score < 60):
                    for claim in uncertain:
                        st.markdown(f"- {claim}")
            else:
                st.success("✅ No specific unverifiable claims flagged.")
        with col2:
            if verified:
                with st.expander("✅ Grounded by tools", expanded=False):
                    for tool in verified:
                        st.markdown(f"- {tool.capitalize()}")
            else:
                st.caption("No live-tool grounding detected.")


# ── Sidebar (Zero Blocking Network Calls on Page Load) ────────────────────────

with st.sidebar:
    st.header("⚙️ System & Alerts")
    mode_badge = "🚀 Distributed API + Kafka" if BACKEND_API_URL else "💻 Local Direct Mode"
    st.caption(f"Mode: **{mode_badge}**")
    user_id = st.text_input("User ID", value="demo-user")

    if BACKEND_API_URL:
        with st.expander("🔔 Notification Preferences"):
            email = st.text_input("Email (Mailpit / SMTP)", placeholder="traveler@example.com")
            webhook_url = st.text_input("Webhook URL (Slack/Discord)", placeholder="https://...")
            enable_email = st.checkbox("Email notifications", value=True)
            enable_webhook = st.checkbox("Webhook notifications", value=False)
            if st.button("Save Preferences"):
                try:
                    httpx.put(
                        f"{BACKEND_API_URL}/api/v1/notifications/preferences",
                        json={
                            "user_id": user_id,
                            "email": email or None,
                            "webhook_url": webhook_url or None,
                            "enable_email": enable_email,
                            "enable_webhook": enable_webhook,
                            "enable_in_app": True,
                        },
                        timeout=15.0,
                    ).raise_for_status()
                    st.success("Preferences saved!")
                except Exception as exc:
                    st.error(f"Failed: {exc}")

        with st.expander("🚨 Proactive Trip Alerts (Kafka)"):
            watch_type = st.selectbox("Alert Type", ["weather", "fx"])
            if watch_type == "weather":
                city = st.text_input("City to watch", placeholder="Tokyo")
                if st.button("Create Weather Watch") and city:
                    httpx.post(
                        f"{BACKEND_API_URL}/api/v1/watches",
                        json={"user_id": user_id, "watch_type": "weather", "target_city": city},
                        timeout=15.0,
                    ).raise_for_status()
                    st.success(f"Watching severe weather for {city}!")
            else:
                c1, c2 = st.columns(2)
                from_ccy = c1.text_input("From", value="USD")
                to_ccy = c2.text_input("To", value="EUR")
                target_rate = st.number_input("Alert when rate >=", min_value=0.0001, value=0.92, format="%.4f")
                if st.button("Create FX Watch"):
                    httpx.post(
                        f"{BACKEND_API_URL}/api/v1/watches",
                        json={
                            "user_id": user_id,
                            "watch_type": "fx",
                            "from_currency": from_ccy,
                            "to_currency": to_ccy,
                            "target_rate": target_rate,
                        },
                        timeout=15.0,
                    ).raise_for_status()
                    st.success(f"Watching {from_ccy}->{to_ccy} >= {target_rate}!")

        with st.expander("📜 Recent Trips"):
            if st.button("Load Recent Trips"):
                try:
                    hist = httpx.get(
                        f"{BACKEND_API_URL}/api/v1/trips",
                        params={"user_id": user_id, "limit": 5},
                        timeout=15.0,
                    ).json()
                    if not hist:
                        st.caption("No trips yet for this user.")
                    for item in hist:
                        st.markdown(f"- `{item['status']}` {item['query'][:45]}...")
                except Exception:
                    st.caption("History unavailable (backend may be waking up).")


# ── Main UI ───────────────────────────────────────────────────────────────────

st.title("🌍 Travel Made Easy")
st.header("How can I help you in planning a trip?")

st.subheader("⌨️ Type your travel request")
with st.form(key="query_form", clear_on_submit=True):
    user_input = st.text_input(
        "User Input",
        placeholder="e.g. 5-day trip to Paris with budget breakdown",
    )
    force_refresh = st.checkbox("Bypass cache (force fresh generation)", value=False)
    submit_button = st.form_submit_button("Send")

st.subheader("🎙️ Or speak your travel request")
audio_file = st.file_uploader("Upload an audio file (wav / mp3 / m4a)", type=["wav", "mp3", "m4a"])

if submit_button and user_input.strip():
    try:
        if BACKEND_API_URL:
            trip_data = submit_and_stream_via_api(user_input, user_id=user_id, force_refresh=force_refresh)
        else:
            with st.spinner("🤖 Planning your trip..."):
                trip_data = get_travel_plan_local(user_input)
        render_plan(trip_data)
    except Exception as exc:
        st.error(f"Request failed: {exc}")

if audio_file is not None:
    try:
        with st.spinner("🎧 Transcribing audio..."):
            spoken_text = transcribe_audio(audio_file)
    except Exception as exc:
        st.error(f"Voice transcription is currently unavailable. Details: {exc}")
        st.stop()

    st.success(f"🗣️ You said: **{spoken_text}**")
    if BACKEND_API_URL:
        trip_data = submit_and_stream_via_api(spoken_text, user_id=user_id)
    else:
        with st.spinner("🤖 Planning your trip..."):
            trip_data = get_travel_plan_local(spoken_text)
    render_plan(trip_data, source_label="Voice Input")
