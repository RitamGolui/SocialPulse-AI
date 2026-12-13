import pandas as pd
import numpy as np


def clean_dataframe(df):

    df = df.copy()

    df.columns = [
        str(col).strip()
        for col in df.columns
    ]

    return df


def percentage(value, total):

    if total == 0:
        return 0

    return round(
        (value / total) * 100,
        2
    )


def safe_numeric(series):

    return pd.to_numeric(
        series,
        errors="coerce"
    ).fillna(0)


def top_values(
    series,
    limit=10
):

    if series is None:
        return []

    values = (
        series
        .dropna()
        .astype(str)
        .str.strip()
    )

    values = values[
        values != ""
    ]

    if values.empty:
        return []

    counts = (
        values
        .value_counts()
        .head(limit)
    )

    return [
        {
            "name": str(name),
            "count": int(count)
        }
        for name, count
        in counts.items()
    ]


def analyze_overview(
    df,
    mapping
):

    total_posts = 0

    if mapping.get("TEXT"):
        total_posts = len(df)

    total_users = None

    if mapping.get("USER_ID"):

        col = mapping["USER_ID"]

        if col in df.columns:

            total_users = int(
                df[col]
                .dropna()
                .astype(str)
                .nunique()
            )

    return {
        "total_posts": int(total_posts),
        "total_users": total_users
    }


def analyze_sentiment(
    df,
    mapping,
    vectorizer,
    sentiment_model,
    preprocess_text
):

    text_column = mapping.get("TEXT")

    if not text_column:
        return None

    if text_column not in df.columns:
        return None

    texts = (
        df[text_column]
        .fillna("")
        .astype(str)
    )

    processed_texts = [
        preprocess_text(text)
        for text in texts
    ]

    predictions = []

    if len(processed_texts) > 0:

        X = vectorizer.transform(
            processed_texts
        )

        predictions = sentiment_model.predict(
            X
        )

    if len(predictions) == 0:

        return {
            "positive": 0,
            "negative": 0,
            "neutral": 0,
            "total": 0
        }

    prediction_series = (
        pd.Series(predictions)
        .astype(str)
        .str.lower()
    )

    positive = int(
        (
            prediction_series
            == "positive"
        ).sum()
    )

    negative = int(
        (
            prediction_series
            == "negative"
        ).sum()
    )

    neutral = int(
        (
            prediction_series
            == "neutral"
        ).sum()
    )

    total = len(
        prediction_series
    )

    return {
        "positive": positive,
        "negative": negative,
        "neutral": neutral,
        "positive_percentage": percentage(
            positive,
            total
        ),
        "negative_percentage": percentage(
            negative,
            total
        ),
        "neutral_percentage": percentage(
            neutral,
            total
        ),
        "total": total
    }


def analyze_demographics(
    df,
    mapping
):

    result = {}

    age_column = mapping.get("AGE")

    if age_column and age_column in df.columns:

        age = pd.to_numeric(
            df[age_column],
            errors="coerce"
        ).dropna()

        if not age.empty:

            bins = [
                0,
                17,
                24,
                34,
                44,
                54,
                64,
                200
            ]

            labels = [
                "0-17",
                "18-24",
                "25-34",
                "35-44",
                "45-54",
                "55-64",
                "65+"
            ]

            age_groups = pd.cut(
                age,
                bins=bins,
                labels=labels,
                include_lowest=True
            )

            counts = age_groups.value_counts(
                sort=False
            )

            result["age"] = [
                {
                    "name": str(index),
                    "count": int(value)
                }
                for index, value
                in counts.items()
            ]

    gender_column = mapping.get("GENDER")

    if gender_column and gender_column in df.columns:

        result["gender"] = top_values(
            df[gender_column]
        )

    location_column = mapping.get("LOCATION")

    if location_column and location_column in df.columns:

        result["location"] = top_values(
            df[location_column]
        )

    if not result:
        return None

    return result


def analyze_topics(
    df,
    mapping
):

    entity_column = mapping.get("ENTITY")

    if not entity_column:
        return None

    if entity_column not in df.columns:
        return None

    topics = top_values(
        df[entity_column],
        limit=10
    )

    if not topics:
        return None

    return {
        "topics": topics
    }


def analyze_influence(
    df,
    mapping
):

    user_column = mapping.get("USER_ID")
    mentioned_column = mapping.get("MENTIONED_USER")
    followers_column = mapping.get("FOLLOWERS")

    if not user_column or not mentioned_column:
        return None

    if user_column not in df.columns:
        return None

    if mentioned_column not in df.columns:
        return None

    user_values = (
        df[user_column]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    mentioned_values = (
        df[mentioned_column]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    network_df = pd.DataFrame({
        "source": user_values,
        "target": mentioned_values
    })

    network_df = network_df[
        (network_df["source"] != "") &
        (network_df["target"] != "")
    ]

    if network_df.empty:
        return None

    edges = (
        network_df
        .groupby(
            ["source", "target"]
        )
        .size()
        .reset_index(
            name="mentions"
        )
        .sort_values(
            "mentions",
            ascending=False
        )
        .head(20)
    )

    result = {
        "edges": edges.to_dict(
            orient="records"
        )
    }

    if followers_column:

        if followers_column in df.columns:

            followers = pd.to_numeric(
                df[followers_column],
                errors="coerce"
            )

            result["followers"] = {

                "total": float(
                    followers
                    .fillna(0)
                    .sum()
                ),

                "average": float(
                    followers.mean()
                )
                if not followers.dropna().empty
                else 0
            }

    return result


def analyze_timeline(
    df,
    mapping,
    vectorizer,
    sentiment_model,
    preprocess_text,
    date_order="auto"
):
    """Build daily post-volume and sentiment/topic trends when DATE is mapped."""

    date_column = mapping.get("DATE")

    if not date_column or date_column not in df.columns:
        return None

    raw_dates = df[date_column]

    # Respect an explicitly selected date format. In auto mode, compare both
    # interpretations and prefer day-first when the valid-row counts tie.
    if date_order == "day":
        parsed = pd.to_datetime(raw_dates, errors="coerce", dayfirst=True)
        resolved_order = "day"
        assumed = False
    elif date_order == "month":
        parsed = pd.to_datetime(raw_dates, errors="coerce", dayfirst=False)
        resolved_order = "month"
        assumed = False
    else:
        day_parsed = pd.to_datetime(raw_dates, errors="coerce", dayfirst=True)
        month_parsed = pd.to_datetime(raw_dates, errors="coerce", dayfirst=False)
        day_valid = int(day_parsed.notna().sum())
        month_valid = int(month_parsed.notna().sum())

        if month_valid > day_valid:
            parsed = month_parsed
            resolved_order = "month"
            assumed = False
        else:
            parsed = day_parsed
            ambiguous_rows = day_parsed.notna() & month_parsed.notna() & (day_parsed != month_parsed)
            assumed = bool(ambiguous_rows.any())
            resolved_order = "ambiguous" if assumed else "day"

    valid_mask = parsed.notna()
    if not valid_mask.any():
        return None

    work = df.loc[valid_mask].copy()
    work["__date"] = parsed.loc[valid_mask].dt.normalize()
    grouped = work.groupby("__date", sort=True)
    labels = [d.strftime("%Y-%m-%d") for d in grouped.size().index]
    counts = [int(v) for v in grouped.size().tolist()]

    timeline = {
        "start": labels[0],
        "end": labels[-1],
        "labels": labels,
        "counts": counts,
        "granularity": "day",
        "valid_rows": int(valid_mask.sum()),
        "invalid_rows": int((~valid_mask).sum()),
        "date_order": resolved_order,
        "date_order_assumed": assumed,
    }

    # Calculate daily sentiment counts using the same loaded classifier.
    text_column = mapping.get("TEXT")
    if text_column and text_column in work.columns:
        texts = work[text_column].fillna("").astype(str)
        processed = [preprocess_text(value) for value in texts]
        if processed:
            predictions = pd.Series(
                sentiment_model.predict(vectorizer.transform(processed)),
                index=work.index
            ).astype(str).str.lower()
            work["__sentiment"] = predictions
            sentiment_data = {name: [] for name in ("positive", "negative", "neutral")}
            for date_value in grouped.size().index:
                day_values = work.loc[work["__date"] == date_value, "__sentiment"]
                for name in sentiment_data:
                    sentiment_data[name].append(int((day_values == name).sum()))
            timeline["sentiment"] = sentiment_data

    # Include the five most frequent mapped entities as daily series.
    entity_column = mapping.get("ENTITY")
    if entity_column and entity_column in work.columns:
        entities = work[entity_column].fillna("").astype(str).str.strip()
        top_entities = entities[entities != ""].value_counts().head(5).index.tolist()
        if top_entities:
            topic_data = {}
            for name in top_entities:
                topic_data[str(name)] = [
                    int(((work["__date"] == date_value) & (entities == name)).sum())
                    for date_value in grouped.size().index
                ]
            timeline["topics"] = topic_data

    return timeline


def run_analysis(
    df,
    mapping,
    vectorizer,
    sentiment_model,
    preprocess_text,
    date_order="auto"
):

    df = clean_dataframe(df)

    result = {}

    result["overview"] = analyze_overview(
        df,
        mapping
    )

    result["sentiment"] = analyze_sentiment(
        df,
        mapping,
        vectorizer,
        sentiment_model,
        preprocess_text
    )

    result["demographics"] = analyze_demographics(
        df,
        mapping
    )

    result["topics"] = analyze_topics(
        df,
        mapping
    )

    result["influence"] = analyze_influence(
        df,
        mapping
    )

    result["timeline"] = analyze_timeline(
        df,
        mapping,
        vectorizer,
        sentiment_model,
        preprocess_text,
        date_order
    )

    return result
