"""
Rule-based insight generation for SocialPulse AI.

Every insight is computed from the statistics already stored in a report
(report["analytics"]), using fixed rules. No external AI service is called,
so results are deterministic and work offline.

Each insight is a dict: {"level": "good" | "warn" | "info" | "note", "text": str}
"""

from collections import defaultdict


FIELD_LABELS = {
    "TEXT": "Post Text",
    "USER_ID": "User ID",
    "AGE": "Age",
    "GENDER": "Gender",
    "LOCATION": "Location",
    "ENTITY": "Entity / Topic",
    "MENTIONED_USER": "Mentioned User",
    "FOLLOWERS": "Followers",
    "DATE": "Date / Time",
}


def _pct(part, total):
    if not total:
        return 0.0
    return round(part / total * 100, 1)


def _posts(n):
    return f"{n:,} post" + ("" if n == 1 else "s")


def _item(level, text):
    return {"level": level, "text": text}


def _analytics(report):
    return report.get("analytics") or {}


def _total_posts(report):
    overview = _analytics(report).get("overview") or {}
    return int(overview.get("total_posts") or report.get("rows") or 0)


# ---------------------------------------------------------------- overview
def overview_insights(report):

    overview = _analytics(report).get("overview") or {}
    posts = _total_posts(report)
    users = overview.get("total_users")

    result = []

    if users:
        result.append(_item(
            "info",
            f"The dataset has {posts:,} posts from {users:,} unique users, "
            f"about {posts / users:.1f} posts per user."
        ))
    else:
        result.append(_item(
            "info",
            f"The dataset has {posts:,} posts. No user column is mapped, "
            "so per-user figures are not available."
        ))

    mapping = report.get("mapping") or {}
    missing = [
        label for key, label in FIELD_LABELS.items()
        if key not in mapping
    ]

    if missing:
        result.append(_item(
            "note",
            "Not mapped: " + ", ".join(missing) + ". "
            "Mapping these columns unlocks the matching sections."
        ))
    else:
        result.append(_item(
            "good",
            "Every available field is mapped, so all sections can be calculated."
        ))

    return result


# --------------------------------------------------------------- sentiment
def sentiment_insights(report):

    sentiment = _analytics(report).get("sentiment")

    if not sentiment or not sentiment.get("total"):
        return [_item("warn", "No sentiment results are available for this report.")]

    total = sentiment["total"]

    counts = {
        "Positive": sentiment.get("positive", 0),
        "Negative": sentiment.get("negative", 0),
        "Neutral": sentiment.get("neutral", 0),
    }

    ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    top_name, top_count = ranked[0]
    second_name, second_count = ranked[1]

    top_share = _pct(top_count, total)
    second_share = _pct(second_count, total)

    result = []

    if top_share - second_share < 3:
        result.append(_item(
            "info",
            f"Sentiment is split closely between {top_name.lower()} "
            f"({top_share}%) and {second_name.lower()} ({second_share}%)."
        ))
    else:
        result.append(_item(
            "good" if top_name == "Positive" else
            "warn" if top_name == "Negative" else "info",
            f"{top_name} is the largest sentiment group at {top_share}% "
            f"({top_count:,} of {total:,} posts)."
        ))

    pos_pct = _pct(counts["Positive"], total)
    neg_pct = _pct(counts["Negative"], total)
    neu_pct = _pct(counts["Neutral"], total)
    net = round(pos_pct - neg_pct, 1)

    if net >= 10:
        level, meaning = "good", "clearly more positive than negative"
    elif net <= -10:
        level, meaning = "warn", "clearly more negative than positive"
    else:
        level, meaning = "info", "fairly balanced between positive and negative"

    result.append(_item(
        level,
        f"Net sentiment is {net:+.1f} points (positive share minus negative "
        f"share), so the conversation is {meaning}."
    ))

    if neu_pct < 15:
        result.append(_item(
            "info",
            f"Only {neu_pct}% of posts are neutral, so most posts express a "
            "clear opinion."
        ))
    elif neu_pct > 40:
        result.append(_item(
            "info",
            f"{neu_pct}% of posts are neutral, so much of the conversation "
            "is informational or undecided."
        ))

    result.append(_item(
        "note",
        "Labels come from a Bag-of-Words logistic regression model "
        "(about 90% accuracy on its own held-out test set, trained on "
        "gaming and tech tweets). Differences of a few points can be "
        "model error."
    ))

    return result


# ------------------------------------------------------------ demographics
def demographic_insights(report):

    demographics = _analytics(report).get("demographics")

    if not demographics:
        return [_item(
            "warn",
            "No age, gender or location column is mapped, so there is "
            "nothing to summarise here."
        )]

    posts = _total_posts(report)
    result = []

    # --- age
    age = demographics.get("age") or []
    age_total = sum(int(x.get("count", 0)) for x in age)

    if age_total:
        top = max(age, key=lambda x: x.get("count", 0))
        result.append(_item(
            "info",
            f"The largest age group is {top['name']} "
            f"({_pct(top['count'], age_total)}% of posts with a valid age)."
        ))

        by_name = {x["name"]: int(x.get("count", 0)) for x in age}
        under_25 = by_name.get("0-17", 0) + by_name.get("18-24", 0)
        over_45 = (
            by_name.get("45-54", 0)
            + by_name.get("55-64", 0)
            + by_name.get("65+", 0)
        )

        result.append(_item(
            "info",
            f"{_pct(under_25, age_total)}% of the audience is under 25 and "
            f"{_pct(over_45, age_total)}% is 45 or older."
        ))

        excluded = posts - age_total
        if excluded > 0:
            result.append(_item(
                "note",
                f"{_posts(excluded)} with a missing or invalid age "
                f"{'is' if excluded == 1 else 'are'} not counted in the "
                "age groups."
            ))

    # --- gender
    gender = demographics.get("gender") or []
    gender_total = sum(int(x.get("count", 0)) for x in gender)

    if gender_total:
        ranked = sorted(gender, key=lambda x: x.get("count", 0), reverse=True)
        lead = ranked[0]
        text = (
            f"{lead['name']} is the largest gender group "
            f"({_pct(lead['count'], gender_total)}% of posts with a gender value)"
        )
        if len(ranked) > 1:
            text += (
                f", followed by {ranked[1]['name']} "
                f"({_pct(ranked[1]['count'], gender_total)}%)"
            )
        result.append(_item("info", text + "."))

        unknown = int(demographics.get("gender_unknown") or 0)
        if unknown > 0:
            result.append(_item(
                "note",
                f"{_posts(unknown)} without a gender value "
                f"{'is' if unknown == 1 else 'are'} not shown."
            ))

    # --- location
    location = demographics.get("location") or []

    if location and posts:
        ranked = sorted(location, key=lambda x: x.get("count", 0), reverse=True)
        lead = ranked[0]
        result.append(_item(
            "info",
            f"{lead['name']} is the most common location "
            f"({int(lead['count']):,} posts, {_pct(lead['count'], posts)}% "
            "of all posts)."
        ))

        if len(ranked) >= 3:
            top3 = sum(int(x["count"]) for x in ranked[:3])
            result.append(_item(
                "info",
                "The top three locations together account for "
                f"{_pct(top3, posts)}% of posts."
            ))

    if not result:
        result.append(_item("warn", "No usable demographic values were found."))

    return result


# ------------------------------------------------------------------ topics
def topic_insights(report):

    topics = (_analytics(report).get("topics") or {}).get("topics") or []

    if not topics:
        return [_item(
            "warn",
            "No topic column is mapped, so topic insights are not available."
        )]

    posts = _total_posts(report)
    ranked = sorted(topics, key=lambda x: x.get("count", 0), reverse=True)

    lead = ranked[0]
    lead_count = int(lead["count"])

    result = [_item(
        "info",
        f"{lead['name']} is the most discussed topic with {lead_count:,} "
        f"posts ({_pct(lead_count, posts)}% of all posts)."
    )]

    if len(ranked) >= 2:
        second = ranked[1]
        gap = lead_count - int(second["count"])

        if gap <= max(1, 0.1 * lead_count):
            result.append(_item(
                "info",
                f"{lead['name']} is almost tied with {second['name']} "
                f"(only {gap:,} posts apart)."
            ))
        else:
            result.append(_item(
                "info",
                f"{lead['name']} leads {second['name']} by {gap:,} posts."
            ))

    if len(ranked) >= 3 and posts:
        top3 = sum(int(x["count"]) for x in ranked[:3])
        result.append(_item(
            "info",
            f"The top three topics together make up {_pct(top3, posts)}% "
            "of all posts."
        ))

    average = sum(int(x["count"]) for x in ranked) / len(ranked)

    if len(ranked) >= 3:
        if lead_count < 1.5 * average:
            result.append(_item(
                "info",
                "Attention is spread fairly evenly: no single topic dominates."
            ))
        else:
            result.append(_item(
                "info",
                "Attention is concentrated: the leading topic is well above "
                "the average of the others."
            ))

    result.append(_item(
        "note",
        "Topics are the values in your Entity / Topic column. They are "
        "counted, not discovered from the post text."
    ))

    return result


# --------------------------------------------------------------- influence
def influence_insights(report):

    influence = _analytics(report).get("influence")

    if not influence:
        return [_item(
            "warn",
            "Map both a User ID and a Mentioned User column to see "
            "influence and network insights."
        )]

    edges = influence.get("edges") or []
    result = []

    if edges:
        strongest = max(edges, key=lambda e: e.get("mentions", 0))
        strongest_n = int(strongest["mentions"])

        result.append(_item(
            "info",
            f"The strongest connection is {strongest['source']} → "
            f"{strongest['target']} with {strongest_n:,} "
            f"mention{'s' if strongest_n != 1 else ''}."
        ))

        received = defaultdict(int)
        links_in = defaultdict(int)
        sent = defaultdict(int)

        for e in edges:
            n = int(e.get("mentions", 0))
            received[e["target"]] += n
            links_in[e["target"]] += 1
            sent[e["source"]] += n

        top_target = max(received, key=received.get)
        top_source = max(sent, key=sent.get)

        if received[top_target] > 1 and links_in[top_target] > 1:
            result.append(_item(
                "info",
                f"{top_target} is mentioned most among the top links "
                f"({received[top_target]:,} mentions from "
                f"{links_in[top_target]} different users)."
            ))

        result.append(_item(
            "info",
            f"{top_source} mentions other users most often among the top "
            f"links ({sent[top_source]:,} mentions)."
        ))

        if strongest_n <= 2:
            result.append(_item(
                "info",
                f"No single relationship dominates: the strongest link has "
                f"only {strongest_n} mention{'s' if strongest_n != 1 else ''}."
            ))

    followers = influence.get("followers")

    if followers:
        total = float(followers.get("total", 0))
        average = float(followers.get("average", 0))
        result.append(_item(
            "info",
            f"Users in this dataset have {total:,.0f} followers combined, "
            f"an average of {average:,.0f} per user."
        ))

    if not result:
        result.append(_item("warn", "No mention links were found in this dataset."))

    result.append(_item(
        "note",
        "Network insights use only the 20 strongest mention links, not "
        "every connection in the dataset."
    ))

    return result


# ------------------------------------------------------------------- trend
def _change_pct(first, second):
    if not first:
        return None
    return round((second - first) / first * 100, 1)


def trend_insights(report):

    analytics = _analytics(report)
    timeline = analytics.get("timeline")
    mapping = report.get("mapping") or {}
    posts = _total_posts(report)

    if not timeline:

        if "DATE" in mapping:
            return [_item(
                "warn",
                f"The mapped date column '{mapping['DATE']}' has no values "
                "that could be read as dates, so trends cannot be calculated."
            )]

        topics = len((analytics.get("topics") or {}).get("topics") or [])
        links = len((analytics.get("influence") or {}).get("edges") or [])

        return [
            _item(
                "warn",
                "No date or time column is mapped, so real trends cannot be "
                "calculated. This section cannot say whether activity is "
                "rising or falling."
            ),
            _item(
                "info",
                f"For now it only summarises dataset size: {posts:,} posts, "
                f"{topics} topics and {links} network links."
            ),
            _item(
                "note",
                "Map a Date / Time column to enable volume-over-time and "
                "sentiment-over-time insights."
            ),
        ]

    labels = timeline.get("labels") or []
    counts = timeline.get("counts") or []
    unit = timeline.get("granularity", "day")
    valid = int(timeline.get("valid_rows", 0))
    invalid = int(timeline.get("invalid_rows", 0))

    result = [_item(
        "info",
        f"Posts span {timeline['start']} to {timeline['end']}, grouped by "
        f"{unit} ({len(labels)} {unit}s)."
    )]

    if counts:
        peak_i = max(range(len(counts)), key=lambda i: counts[i])
        average = valid / len(counts)

        result.append(_item(
            "info",
            f"Activity peaked at {labels[peak_i]} with {counts[peak_i]:,} "
            f"posts, against an average of {average:,.1f} per {unit}."
        ))

        if len(counts) >= 4:
            half = len(counts) // 2
            first = sum(counts[:half])
            second = sum(counts[len(counts) - half:])
            change = _change_pct(first, second)

            if change is not None:
                if change >= 10:
                    result.append(_item(
                        "info",
                        f"Activity is rising: the later half of the period has "
                        f"{change:+.1f}% more posts than the earlier half."
                    ))
                elif change <= -10:
                    result.append(_item(
                        "info",
                        f"Activity is falling: the later half of the period has "
                        f"{abs(change):.1f}% fewer posts than the earlier half."
                    ))
                else:
                    result.append(_item(
                        "info",
                        "Activity is roughly steady between the earlier and "
                        "later halves of the period."
                    ))

    sent = timeline.get("sentiment")

    if sent and len(counts) >= 4:
        half = len(counts) // 2

        def net(slice_):
            pos = sum(sent["positive"][slice_])
            neg = sum(sent["negative"][slice_])
            tot = pos + neg + sum(sent["neutral"][slice_])
            return _pct(pos, tot) - _pct(neg, tot)

        early = net(slice(0, half))
        late = net(slice(len(counts) - half, len(counts)))
        shift = round(late - early, 1)

        if shift >= 5:
            level, word = "good", "improved"
        elif shift <= -5:
            level, word = "warn", "worsened"
        else:
            level, word = "info", "stayed about the same"

        result.append(_item(
            level,
            f"Net sentiment {word} over time: {early:+.1f} in the earlier "
            f"half vs {late:+.1f} in the later half."
        ))

    topics = timeline.get("topics")

    if topics:
        totals = {name: sum(v) for name, v in topics.items()}
        lead = max(totals, key=totals.get)
        result.append(_item(
            "info",
            f"{lead} is the most active topic over this period "
            f"({totals[lead]:,} posts with a valid date)."
        ))

    order = timeline.get("date_order")

    if timeline.get("date_order_assumed"):
        result.append(_item(
            "note",
            "Every date in the file could be read day-first or month-first "
            "(for example 03/04/2024), so day-first was assumed. If your "
            "data is month-first, set Date order when mapping and run the "
            "analysis again."
        ))
    elif order in ("day", "month"):
        result.append(_item(
            "note",
            f"Dates were read {order}-first."
        ))

    if invalid > 0:
        result.append(_item(
            "note",
            f"{_posts(invalid)} with a missing or unreadable date "
            f"{'is' if invalid == 1 else 'are'} not included in the trend charts."
        ))

    return result


SECTIONS = {
    "overview": overview_insights,
    "sentiment": sentiment_insights,
    "demographic": demographic_insights,
    "topic": topic_insights,
    "influence": influence_insights,
    "trend": trend_insights,
}


def build_insights(section, report):

    builder = SECTIONS.get(section)

    if builder is None:
        raise ValueError(f"Unknown section '{section}'.")

    return {
        "section": section,
        "method": "rule-based statistics",
        "insights": builder(report),
    }