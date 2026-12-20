import datetime
import json
import os
import time

import httpx
import streamlit as st

st.set_page_config(
    page_title="Travel Made Easy",
    page_icon="✈️",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ── Subtle Consumer-App Styling ───────────────────────────────────────────────
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2.2rem;
        padding-bottom: 3rem;
        max-width: 820px;
    }
    .hero-title {
        font-size: 2.4rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin-bottom: 0.25rem;
    }
    .hero-subtitle {
        font-size: 1.05rem;
        opacity: 0.78;
        margin-bottom: 1.5rem;
    }
    .meta-pill {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.82rem;
        background: rgba(128, 128, 128, 0.15);
        margin-right: 0.45rem;
        margin-bottom: 0.4rem;
    }
    div[data-testid="stForm"] {
        border-radius: 14px;
        padding: 1.25rem 1.4rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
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

if "active_trip" not in st.session_state:
    st.session_state.active_trip = None
if "prefill_query" not in st.session_state:
    st.session_state.prefill_query = ""


# ── Backend Client (FastAPI + SSE with Reliable Polling Fallback) ─────────────

def generate_trip_via_api(
    question: str,
    destination: str | None = None,
    days: int | None = None,
) -> dict:
    """Submit trip to backend, stream progress, and guarantee completion via polling fallback."""
    with httpx.Client(timeout=120.0) as client:
        with st.status("Planning your itinerary...", expanded=True) as status_box:
            st.write("Gathering live weather, attractions, dining, and budget estimates...")
            resp = client.post(
                f"{BACKEND_API_URL}/api/v1/trips",
                json={
                    "query": question,
                    "user_id": "web-user",
                    "destination": destination or None,
                    "days": days,
                    "force_refresh": False,
                },
            )
            if resp.status_code == 429:
                retry_after = resp.headers.get("Retry-After", "60")
                raise RuntimeError(f"Too many requests right now. Please try again in {retry_after}s.")
            resp.raise_for_status()
            trip_id = resp.json()["id"]

            # Stream live progress updates (gracefully handle proxy disconnects)
            terminal_seen = False
            try:
                with client.stream(
                    "GET",
                    f"{BACKEND_API_URL}/api/v1/trips/{trip_id}/stream",
                    timeout=90.0,
                ) as stream:
                    for line in stream.iter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        event = json.loads(line.removeprefix("data:").strip())
                        stage = event.get("stage", "")
                        if stage == "planning":
                            st.write("Building your day-by-day itinerary...")
                        elif stage == "validating":
                            st.write("Double-checking details & prices...")
                        elif stage in ("completed", "failed"):
                            terminal_seen = True
                            break
            except Exception:
                pass

            # Reliable polling fallback so a dropped SSE connection never returns an empty plan
            trip_data = client.get(f"{BACKEND_API_URL}/api/v1/trips/{trip_id}").json()
            deadline = time.monotonic() + 90.0
            while trip_data.get("status") not in ("COMPLETED", "FAILED") and time.monotonic() < deadline:
                time.sleep(1.5)
                trip_data = client.get(f"{BACKEND_API_URL}/api/v1/trips/{trip_id}").json()

            if trip_data.get("status") == "FAILED":
                status_box.update(label="Could not generate itinerary", state="error")
                raise RuntimeError(trip_data.get("error_message") or "Trip generation failed.")

            if trip_data.get("status") != "COMPLETED":
                status_box.update(label="Still working — please try again in a moment", state="error")
                raise RuntimeError("The request timed out while generating your itinerary. Please try again.")

            status_box.update(label="Your itinerary is ready!", state="complete", expanded=False)
            return trip_data


def generate_trip_local(question: str) -> dict:
    """Direct fallback when BACKEND_API_URL is not configured."""
    from travel_agent import get_travel_plan
    from utils.response_validator import validate

    plan = get_travel_plan(question)
    validation = validate(question=question, plan=plan)
    return {
        "id": None,
        "query": question,
        "status": "COMPLETED",
        "markdown_plan": plan,
        "validation_report": validation,
        "cache_hit": False,
    }


def render_plan(trip_data: dict) -> None:
    """Render the itinerary, calendar export, and trustworthiness report cleanly."""
    plan = trip_data.get("markdown_plan") or ""
    if not plan.strip():
        st.warning("The itinerary came back empty. Please try generating it again.")
        return

    validation = trip_data.get("validation_report") or {}
    score = validation.get("confidence_score", -1)
    uncertain = validation.get("uncertain_claims", [])
    verified = validation.get("verified_by_tools", [])
    summary = validation.get("summary", "")

    st.divider()

    # Header row with clean metadata & Calendar Download button
    head_left, head_right = st.columns([3, 1.3])
    with head_left:
        st.markdown("### 🗺️ Your Personalized Itinerary")
        pills = [f"<span class='meta-pill'>📅 {datetime.datetime.now().strftime('%b %d, %Y')}</span>"]
        if trip_data.get("cache_hit"):
            pills.append("<span class='meta-pill'>⚡ Instant Result</span>")
        if score is not None and score >= 0:
            pills.append(f"<span class='meta-pill'>🛡️ Confidence {score}/100</span>")
        st.markdown("".join(pills), unsafe_allow_html=True)

    with head_right:
        trip_id = trip_data.get("id")
        if BACKEND_API_URL and trip_id:
            try:
                ics_resp = httpx.get(
                    f"{BACKEND_API_URL}/api/v1/trips/{trip_id}/export/ics", timeout=10.0
                )
                if ics_resp.status_code == 200:
                    st.download_button(
                        label="📅 Save to Calendar",
                        data=ics_resp.content,
                        file_name=f"travel-plan-{trip_id[:8]}.ics",
                        mime="text/calendar",
                        use_container_width=True,
                    )
            except Exception:
                pass

    st.markdown(plan)

    # ── Trustworthiness Report ────────────────────────────────────────────────
    st.divider()
    st.markdown("#### 🔍 Trip Verification Summary")

    if score is None or score == -1:
        st.info("Verification summary wasn't available for this itinerary. Please double-check prices and hours before booking.")
    else:
        if score >= 80:
            st.success(f"**High Confidence ({score}/100)** — Most details are well-grounded.")
        elif score >= 50:
            st.warning(f"**Verify Before Booking ({score}/100)** — Some prices or schedules may vary.")
        else:
            st.error(f"**Low Confidence ({score}/100)** — Double-check key details before booking.")

        if summary:
            st.caption(summary)

        col1, col2 = st.columns(2)
        with col1:
            if uncertain:
                with st.expander(f"⚠️ {len(uncertain)} detail(s) to double-check", expanded=score < 60):
                    for claim in uncertain:
                        st.markdown(f"- {claim}")
            else:
                st.caption("✅ No specific unverified claims flagged.")
        with col2:
            if verified:
                with st.expander("✅ Checked with live data", expanded=False):
                    for item in verified:
                        st.markdown(f"- {item.capitalize()}")


# ── Minimal Collapsed Sidebar (Recent Trips Only) ─────────────────────────────
with st.sidebar:
    st.markdown("### 🧳 My Trips")
    if BACKEND_API_URL:
        if st.button("Load Recent Trips", use_container_width=True):
            try:
                trips = httpx.get(
                    f"{BACKEND_API_URL}/api/v1/trips",
                    params={"user_id": "web-user", "limit": 8},
                    timeout=15.0,
                ).json()
                completed = [t for t in trips if t.get("status") == "COMPLETED"]
                if not completed:
                    st.caption("No saved trips yet.")
                for t in completed:
                    label = t.get("destination") or t.get("query", "Trip")[:36]
                    if st.button(f"🗺️ {label}", key=f"hist_{t['id']}", use_container_width=True):
                        st.session_state.active_trip = t
                        st.rerun()
            except Exception:
                st.caption("Could not load recent trips right now.")
    else:
        st.caption("Plan a trip to see your itinerary here.")


# ── Hero & Trip Planner Form ──────────────────────────────────────────────────
st.markdown("<div class='hero-title'>✈️ Travel Made Easy</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='hero-subtitle'>Plan complete day-by-day trips with real-time weather, local spots, off-beat gems, and budget breakdowns.</div>",
    unsafe_allow_html=True,
)

# Quick inspiration buttons
q_cols = st.columns(4)
presets = [
    ("🗼 Paris · 4d", "4-day trip to Paris with budget breakdown"),
    ("🏯 Tokyo · 5d", "5-day trip to Tokyo with food and hidden gems"),
    ("🏰 Jaipur · 2d", "2-day weekend trip to Jaipur with budget breakdown"),
    ("🌴 Bali · 4d", "4-day relaxing trip to Bali with beaches and cafes"),
]
for col, (btn_label, preset_text) in zip(q_cols, presets):
    if col.button(btn_label, use_container_width=True):
        st.session_state.prefill_query = preset_text

with st.form(key="trip_form"):
    destination_input = st.text_input(
        "Where would you like to go?",
        value=st.session_state.prefill_query,
        placeholder="e.g. 5-day trip to Paris with hotels, food, and budget breakdown",
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        days = st.number_input("Days", min_value=1, max_value=30, value=3, step=1)
    with c2:
        budget = st.selectbox("Budget", ["Mid-range", "Budget-friendly", "Luxury"])
    with c3:
        style = st.selectbox("Travel Vibe", ["Balanced", "Food & Culture", "Off-beat & Local", "Adventure"])

    submitted = st.form_submit_button("✨ Plan My Trip", type="primary", use_container_width=True)

if submitted:
    raw = destination_input.strip()
    if not raw:
        st.warning("Please enter a destination or trip idea first.")
    else:
        # Compose a clean query unless the user already wrote a detailed multi-word prompt
        if len(raw.split()) <= 3:
            full_query = f"{days}-day {budget.lower()} trip to {raw} focusing on {style.lower()} with full budget breakdown"
        else:
            full_query = raw

        st.session_state.prefill_query = ""
        try:
            if BACKEND_API_URL:
                trip_result = generate_trip_via_api(full_query, destination=raw[:80], days=int(days))
            else:
                with st.spinner("Planning your itinerary..."):
                    trip_result = generate_trip_local(full_query)
            st.session_state.active_trip = trip_result
        except Exception as exc:
            st.error(f"Something went wrong: {exc}")

if st.session_state.active_trip:
    render_plan(st.session_state.active_trip)
