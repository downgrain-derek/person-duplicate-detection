"""
Nightly job: detect GM data-quality problems and queue them for review.

Two independent checks now run off the same pull of active GM contacts:

  1. GM duplicates (original behavior)
       2+ active GM contacts at the SAME facility.
       Grouping key = sorted person_ids at that facility.

  2. Multi-facility GMs (new)
       The SAME person (matched by normalized full_name) listed as an
       active GM at 2+ DIFFERENT facilities whose facility.active_status
       = 'Active'. If "Amanda Krankson" is the GM of two active
       facilities, she has very likely left at least one — so it is
       flagged for a human to reconcile. Inactive facilities are excluded
       entirely: a GM still attached to a deactivated facility is almost
       certainly a stale record, not a real second posting.
       Grouping key = sorted person_ids across all active facilities for
       that name.

Design:
  - Every run WIPES incoming_gm_reviews and rebuilds it from scratch.
  - Each row carries a review_type ('gm_duplicate' or 'multi_facility_gm').
  - Both checks reuse the same human-affirmation mechanism: a grouping
    whose sorted person_ids string is marked acceptable in
    gm_review_actions is skipped and never written to incoming_gm_reviews.
    (If the membership later changes — e.g. a new facility/person_id is
    added for that name — the key changes and it reappears as pending,
    which is the desired "re-review on new evidence" behavior.)
  - multi_facility_gm findings ALSO honor a second affirmation form: a
    gm_review_actions row whose (matched_name, facility_id_array) pair
    matches a finding's (normalized name, sorted facility_ids) tuple is
    treated as acceptable and skipped. The facility-id tuple must match
    exactly — adding/removing a facility changes the key and re-queues
    the finding, same "re-review on new evidence" semantics.
  - gm_review_actions is the persistent source of truth for affirmations.
    incoming_gm_reviews is a disposable nightly snapshot.

Run order each night:
  1. Wipe incoming_gm_reviews.
  2. Fetch all active GM contacts (one pass, shared by both checks).
  3. Fetch the set of facility_ids where active_status = 'Active'
     (used to filter the multi-facility GM check only).
  4. Detect GM duplicates (2+ GMs at one facility).
  5. Detect multi-facility GMs (one name at 2+ ACTIVE facilities).
  6. Load the set of person_ids arrays already marked acceptable.
  7. Insert both kinds of finding as pending, skipping acceptable ones.

Required schema additions to incoming_gm_reviews (see migration note in
the chat / README):
  - review_type        text     NOT NULL DEFAULT 'gm_duplicate'
  - matched_name       text     (multi_facility_gm only; the flagged name)
  - facility_id_array  integer[](multi_facility_gm only; all facilities)
  - facility_id        made NULLABLE (multi_facility_gm rows span many
                        facilities, so this column is NULL for them)

Environment variables required:
  SUPABASE_URL  — https://xxxxx.supabase.co
  SUPABASE_KEY  — your Supabase API key (service role recommended for
                  backend jobs; anon key works if RLS is off on the
                  relevant tables)

Run: python detect_gm_duplicates.py
"""

import os
import re
import sys
from datetime import datetime, timezone
from collections import defaultdict

from dotenv import load_dotenv
from supabase import create_client, Client

load_dotenv()


# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
SUPABASE_URL = os.environ.get("SUPABASE_URL")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY")

if not SUPABASE_URL or not SUPABASE_KEY:
    print("ERROR: set SUPABASE_URL and SUPABASE_KEY env vars", file=sys.stderr)
    sys.exit(1)

PAGE_SIZE = 200
WRITE_BATCH = 500


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    print(f"[{ts}] {msg}", flush=True)


def set_to_string(person_ids: list[int]) -> str:
    return ",".join(str(pid) for pid in person_ids)


def _chunks(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def normalize_name(name) -> str | None:
    """
    Canonical form used to decide whether two GM contacts are 'the same
    person'. Conservative on purpose: lowercase, trim, collapse internal
    whitespace. No nickname/fuzzy matching — that would trade false
    negatives for false positives, and every flagged group already gets a
    human in the loop via the review queue.

    Returns None for empty/blank names so they are never grouped together.
    """
    if name is None:
        return None
    n = re.sub(r"\s+", " ", str(name)).strip().lower()
    return n or None


def compute_current_groupings(gm_rows: list[dict]) -> dict[int, list[int]]:
    """Group person_ids by facility_id. Return only facilities with 2+ GMs."""
    by_facility: dict[int, set[int]] = defaultdict(set)
    for row in gm_rows:
        fid = row.get("facility_id")
        pid = row.get("person_id")
        if fid is None or pid is None:
            continue
        by_facility[fid].add(pid)

    return {
        fid: sorted(pids)
        for fid, pids in by_facility.items()
        if len(pids) >= 2
    }


def compute_multi_facility_gms(
    gm_rows: list[dict], active_facility_ids: set[int]
) -> dict[str, dict]:
    """
    Group GM contacts by normalized name. Return only names that appear at
    2+ DISTINCT facilities whose facility.active_status = 'Active' (a single
    facility with the same name twice is a duplicate, not a multi-facility
    situation — that's the other check).

    Why the active_status filter: a GM left attached to a deactivated
    facility is almost always a stale record left behind when the facility
    was closed/sold, not a real second posting. Counting those facilities
    would generate false-positive duplicates that just train reviewers to
    dismiss the queue. So a GM listed at one active and one inactive
    facility is NOT a duplicate; two active facilities IS.

    Returns:
      normalized_name -> {
          "display_name": str,        # a human-readable original spelling
          "facility_ids": [int, ...], # sorted, distinct ACTIVE facilities
          "person_ids":   [int, ...], # sorted, distinct person_ids at those
      }
    """
    # name -> { facility_id -> set(person_id) }, restricted to active facilities
    by_name: dict[str, dict[int, set[int]]] = defaultdict(lambda: defaultdict(set))
    display_name: dict[str, str] = {}

    for row in gm_rows:
        nm = normalize_name(row.get("full_name"))
        fid = row.get("facility_id")
        pid = row.get("person_id")
        if nm is None or fid is None or pid is None:
            continue
        if fid not in active_facility_ids:
            continue
        by_name[nm][fid].add(pid)
        display_name.setdefault(nm, str(row.get("full_name")).strip())

    result: dict[str, dict] = {}
    for nm, fac_map in by_name.items():
        if len(fac_map) >= 2:  # same name, 2+ different active facilities
            person_ids = sorted({p for pids in fac_map.values() for p in pids})
            result[nm] = {
                "display_name": display_name.get(nm, nm),
                "facility_ids": sorted(fac_map.keys()),
                "person_ids":   person_ids,
            }
    return result


# ----------------------------------------------------------------------------
# Main stages
# ----------------------------------------------------------------------------
def wipe_reviews_table(client: Client) -> None:
    log("Stage 0: wiping incoming_gm_reviews...")
    before = (
        client.table("incoming_gm_reviews")
        .select("id", count="exact").limit(1).execute().count
    ) or 0
    client.table("incoming_gm_reviews").delete().gte("id", 0).execute()
    log(f"  deleted {before:,} rows")


def fetch_active_gm_rows(client: Client) -> list[dict]:
    """
    Fetch active GM contacts from person2. Shared by both detectors.

    GM criteria (all must hold; rows with NULL on any structured field
    are excluded by the equality/containment semantics):
      - status = 'active'
      - seniority_id = 1
      - job_function_id contains 10           (array containment)
      - job_title contains "general manager"  (case-insensitive)
      - job_title does NOT contain "assistant"
    """
    log("Stage 1: fetching active GM contacts...")

    total_count = (
        client.table("person2")
        .select("person_id", count="exact").limit(1).execute().count
    )
    active_count = (
        client.table("person2")
        .select("person_id", count="exact")
        .eq("status", "active").limit(1).execute().count
    )
    gm_function_count = (
        client.table("person2")
        .select("person_id", count="exact")
        .eq("status", "active")
        .eq("seniority_id", 1)
        .contains("job_function_id", ["10"])
        .limit(1).execute().count
    )
    log(
        f"  person2: {total_count:,} total, {active_count:,} active, "
        f"{gm_function_count:,} active+seniority_id=1+job_function_id⊇{{10}}"
    )

    matches: list[dict] = []
    start = 0
    pages = 0
    while True:
        resp = (
            client.table("person2")
            .select("person_id, facility_id, job_title, full_name")
            .eq("status", "active")
            .eq("seniority_id", 1)
            .contains("job_function_id", ["10"])
            .ilike("job_title", "%general manager%")
            .filter("job_title", "not.ilike", "%assistant%")
            .range(start, start + PAGE_SIZE - 1)
            .execute()
        )
        batch = resp.data or []
        if not batch:
            break
        matches.extend(batch)
        start += len(batch)
        pages += 1

    # Defensive null/blank filter (matches NULLIF(TRIM(...)) IS NOT NULL)
    gm_rows = [
        r for r in matches
        if r.get("job_title") and str(r["job_title"]).strip()
    ]

    log(f"  {len(matches):,} rows matched ({pages} pages)")
    if len(matches) != len(gm_rows):
        log(f"  {len(matches) - len(gm_rows):,} dropped for null/blank job_title")
    if matches and len(matches) % PAGE_SIZE == 0:
        log(f"  WARNING: match count is an exact multiple of PAGE_SIZE "
            f"({PAGE_SIZE}) — verify pagination didn't cut off")

    return gm_rows


def fetch_active_facility_ids(client: Client) -> set[int]:
    """Fetch facility_ids where facility.active_status = 'Active'.

    Used only by the multi-facility GM check, so an "Amanda Krankson" still
    listed at a deactivated facility doesn't create a false duplicate
    against her real current facility.
    """
    log("Stage 2: fetching active facility ids...")

    total_count = (
        client.table("facility")
        .select("facility_id", count="exact").limit(1).execute().count
    )
    active_count = (
        client.table("facility")
        .select("facility_id", count="exact")
        .eq("active_status", "Active").limit(1).execute().count
    )
    log(f"  facility: {total_count:,} total, {active_count:,} active")

    active_ids: set[int] = set()
    start = 0
    while True:
        resp = (
            client.table("facility")
            .select("facility_id")
            .eq("active_status", "Active")
            .range(start, start + PAGE_SIZE - 1)
            .execute()
        )
        batch = resp.data or []
        if not batch:
            break
        for r in batch:
            fid = r.get("facility_id")
            if fid is not None:
                active_ids.add(fid)
        start += len(batch)

    log(f"  loaded {len(active_ids):,} active facility ids")
    return active_ids


def detect_current_groupings(
    client: Client, gm_rows: list[dict]
) -> dict[int, list[int]]:
    """GM duplicates: 2+ active GMs at the same facility."""
    log("Stage 3: detecting GM duplicates (2+ GMs at one facility)...")
    groupings = compute_current_groupings(gm_rows)
    log(f"  found {len(groupings):,} facilities with 2+ active GMs")
    if groupings:
        sample_groupings(client, groupings, n=10)
    return groupings


def detect_multi_facility_gms(
    client: Client, gm_rows: list[dict], active_facility_ids: set[int]
) -> dict[str, dict]:
    """Multi-facility GMs: one name listed as GM at 2+ ACTIVE facilities."""
    log("Stage 4: detecting multi-facility GMs (same name at 2+ active facilities)...")
    mf = compute_multi_facility_gms(gm_rows, active_facility_ids)
    log(f"  found {len(mf):,} names appearing at 2+ active facilities")
    if mf:
        sample_multi_facility(mf, n=10)
    return mf


def sample_groupings(client: Client, groupings: dict[int, list[int]], n: int = 10) -> None:
    """Log full details for a sample of detected groupings (debugging aid)."""
    import random

    triplets = [(f, ps) for f, ps in groupings.items() if len(ps) >= 3]
    pairs    = [(f, ps) for f, ps in groupings.items() if len(ps) == 2]
    random.shuffle(triplets)
    random.shuffle(pairs)

    sample = triplets[:min(5, len(triplets))]
    sample += pairs[:n - len(sample)]
    if not sample:
        return

    all_person_ids: list[int] = []
    for _, pids in sample:
        all_person_ids.extend(pids)

    resp = (
        client.table("person2")
        .select("person_id, facility_id, full_name, job_title, source")
        .in_("person_id", all_person_ids)
        .execute()
    )
    by_key = {(r.get("facility_id"), r.get("person_id")): r for r in (resp.data or [])}

    log("")
    log(f"  === Sample of {len(sample)} detected groupings ===")
    for facility_id, person_ids in sample:
        log(f"  Facility {facility_id} ({len(person_ids)} GM contacts):")
        for pid in person_ids:
            row = by_key.get((facility_id, pid))
            if row is None:
                log(f"    - person_id={pid}  [not found in person2]")
                continue
            name   = row.get("full_name") or "(no name)"
            title  = row.get("job_title") or "(no title)"
            source = row.get("source") or "(no source)"
            log(f"    - person_id={pid}  {name!r}  | {title}  | source: {source}")
        log("")


def sample_multi_facility(mf: dict[str, dict], n: int = 10) -> None:
    """Log a sample of multi-facility GM findings (debugging aid)."""
    import random

    items = list(mf.values())
    # Surface the most suspicious first (more facilities = more suspicious).
    items.sort(key=lambda d: len(d["facility_ids"]), reverse=True)
    head = items[:max(0, n // 2)]
    tail = items[max(0, n // 2):]
    random.shuffle(tail)
    sample = head + tail[:n - len(head)]
    if not sample:
        return

    log("")
    log(f"  === Sample of {len(sample)} multi-facility GM findings ===")
    for d in sample:
        log(f"  {d['display_name']!r}  at {len(d['facility_ids'])} facilities "
            f"{d['facility_ids']}  (person_ids {d['person_ids']})")
    log("")


def fetch_acceptable_groupings(
    client: Client,
) -> tuple[set[str], set[tuple[str, tuple[int, ...]]]]:
    """Load acceptable affirmations from gm_review_actions in two forms.

    Returns:
      (acceptable_person_ids, acceptable_name_fac)

      acceptable_person_ids
        Canonical sorted person_ids strings. Used to skip findings of
        either review_type whose person_id_set matches.

      acceptable_name_fac
        Set of (normalized_name, sorted facility_id tuple) pairs. Used
        ONLY by the multi_facility_gm check — the review UI now lets a
        human affirm "this name is legitimately the GM of this exact set
        of facilities" without enumerating person_ids.

    Both sets are populated from the same row scan (action_type ILIKE
    '%acceptable%'). A row contributes to either set independently based
    on which columns it has populated.
    """
    log("Stage 5: fetching acceptable groupings from gm_review_actions...")

    rows: list[dict] = []
    start = 0
    while True:
        resp = (
            client.table("gm_review_actions")
            .select("person_ids, matched_name, facility_id_array")
            .ilike("action_type", "%acceptable%")
            .range(start, start + PAGE_SIZE - 1)
            .execute()
        )
        batch = resp.data or []
        if not batch:
            break
        rows.extend(batch)
        start += len(batch)

    acceptable_person_ids: set[str] = set()
    acceptable_name_fac: set[tuple[str, tuple[int, ...]]] = set()
    for row in rows:
        pid_arr = row.get("person_ids")
        if pid_arr:
            try:
                acceptable_person_ids.add(
                    set_to_string(sorted(int(x) for x in pid_arr))
                )
            except (TypeError, ValueError):
                pass

        nm = normalize_name(row.get("matched_name"))
        fac_arr = row.get("facility_id_array")
        if nm and fac_arr:
            try:
                acceptable_name_fac.add(
                    (nm, tuple(sorted(int(x) for x in fac_arr)))
                )
            except (TypeError, ValueError):
                pass

    log(
        f"  {len(rows):,} acceptable action rows, "
        f"{len(acceptable_person_ids):,} unique person_id groupings, "
        f"{len(acceptable_name_fac):,} unique (name, facilities) pairs"
    )
    return acceptable_person_ids, acceptable_name_fac


def insert_groupings(
    client: Client,
    groupings: dict[int, list[int]],
    acceptable_keys: set[str],
) -> dict:
    """Insert GM-duplicate groupings as pending, skipping acceptable ones."""
    log("Stage 6a: inserting GM-duplicate findings...")
    stats = {"inserted_pending": 0, "skipped_acceptable": 0}
    now_iso = datetime.now(timezone.utc).isoformat()

    inserts: list[dict] = []
    for facility_id, person_ids in groupings.items():
        person_id_str = set_to_string(person_ids)
        if person_id_str in acceptable_keys:
            stats["skipped_acceptable"] += 1
            continue
        inserts.append({
            "review_type":      "gm_duplicate",
            "facility_id":      facility_id,
            "facility_id_array": None,
            "matched_name":     None,
            "person_id_set":    person_id_str,
            "person_id_array":  person_ids,
            "candidate_count":  len(person_ids),
            "status":           "pending",
            "first_seen_at":    now_iso,
            "last_seen_at":     now_iso,
        })
        stats["inserted_pending"] += 1

    for chunk in _chunks(inserts, WRITE_BATCH):
        client.table("incoming_gm_reviews").insert(chunk).execute()

    for k, v in stats.items():
        log(f"  {k}: {v}")
    return stats


def insert_multi_facility_groupings(
    client: Client,
    mf: dict[str, dict],
    acceptable_keys: set[str],
    acceptable_name_fac: set[tuple[str, tuple[int, ...]]],
) -> dict:
    """Insert multi-facility GM findings as pending, skipping acceptable ones.

    A finding is treated as acceptable if EITHER:
      - its sorted person_ids string is in acceptable_keys, OR
      - its (normalized_name, sorted facility_ids tuple) is in
        acceptable_name_fac — the newer affirmation form that lets a
        reviewer approve "this person legitimately runs exactly these
        facilities" without enumerating person_ids.
    """
    log("Stage 6b: inserting multi-facility GM findings...")
    stats = {"inserted_pending": 0, "skipped_acceptable": 0}
    now_iso = datetime.now(timezone.utc).isoformat()

    inserts: list[dict] = []
    for normalized_name, d in mf.items():
        person_ids = d["person_ids"]
        facility_ids = d["facility_ids"]
        person_id_str = set_to_string(person_ids)
        name_fac_key = (normalized_name, tuple(facility_ids))
        if person_id_str in acceptable_keys or name_fac_key in acceptable_name_fac:
            stats["skipped_acceptable"] += 1
            continue
        inserts.append({
            "review_type":      "multi_facility_gm",
            "facility_id":      None,                  # spans many facilities
            "facility_id_array": d["facility_ids"],
            "matched_name":     d["display_name"],
            "person_id_set":    person_id_str,
            "person_id_array":  person_ids,
            # candidate_count = number of facilities this name spans, so the
            # queue can prioritize the worst offenders.
            "candidate_count":  len(d["facility_ids"]),
            "status":           "pending",
            "first_seen_at":    now_iso,
            "last_seen_at":     now_iso,
        })
        stats["inserted_pending"] += 1

    for chunk in _chunks(inserts, WRITE_BATCH):
        client.table("incoming_gm_reviews").insert(chunk).execute()

    for k, v in stats.items():
        log(f"  {k}: {v}")
    return stats


def print_summary(client: Client) -> None:
    def _count(review_type: str | None) -> int:
        q = client.table("incoming_gm_reviews").select("id", count="exact")
        if review_type is not None:
            q = q.eq("review_type", review_type)
        return q.limit(1).execute().count or 0

    total = _count(None)
    dup = _count("gm_duplicate")
    mf = _count("multi_facility_gm")
    log(f"Queue snapshot: {total} pending "
        f"({dup} gm_duplicate, {mf} multi_facility_gm)")


# ----------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------
def main() -> None:
    client: Client = create_client(SUPABASE_URL, SUPABASE_KEY)
    log("GM review detection job starting")

    wipe_reviews_table(client)
    gm_rows = fetch_active_gm_rows(client)
    active_facility_ids = fetch_active_facility_ids(client)
    duplicates = detect_current_groupings(client, gm_rows)
    multi_facility = detect_multi_facility_gms(client, gm_rows, active_facility_ids)
    acceptable_pids, acceptable_name_fac = fetch_acceptable_groupings(client)
    insert_groupings(client, duplicates, acceptable_pids)
    insert_multi_facility_groupings(
        client, multi_facility, acceptable_pids, acceptable_name_fac
    )
    print_summary(client)

    log("Done.")


if __name__ == "__main__":
    main()
