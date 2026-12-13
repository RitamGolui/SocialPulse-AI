from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException,
    Form,
    Header
)

from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse

from pathlib import Path

import pandas as pd

import io
import uuid
import json

import joblib

from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
    KeepTogether
)
from reportlab.lib.units import mm
from reportlab.graphics.shapes import (
    Drawing,
    Line,
    PolyLine,
    String,
    Rect,
    Circle
)

from xml.sax.saxutils import escape as xml_escape
from reportlab.pdfbase.pdfmetrics import stringWidth

from preprocessing import preprocess_text
from analysis import run_analysis
from insights import build_insights


BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(
    title="SocialPulse AI",
    version="1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

try:
    vectorizer = joblib.load(
        BASE_DIR / "bow_Vectorizer.pkl"
    )

    sentiment_model = joblib.load(
        BASE_DIR / "bow_sentiment_model.pkl"
    )

    MODEL_LOADED = True

    print("✓ Sentiment model loaded")

except Exception as e:
    vectorizer = None
    sentiment_model = None
    MODEL_LOADED = False
    print("✗ Model loading failed:", e)


# REPLACED GLOBAL LIST WITH A DICTIONARY TO STORE SESSIONS
user_reports = {}

ALLOWED_FIELDS = {
    "TEXT": "Post Text",
    "USER_ID": "User ID",
    "AGE": "Age",
    "GENDER": "Gender",
    "LOCATION": "Location",
    "ENTITY": "Entity / Topic",
    "MENTIONED_USER": "Mentioned User",
    "FOLLOWERS": "Followers",
    "DATE": "Date / Time"
}


@app.get("/")
async def home():
    index_file = BASE_DIR / "index.html"

    if not index_file.exists():
        raise HTTPException(
            status_code=404,
            detail="index.html not found."
        )

    return FileResponse(index_file)


@app.get("/socialpulse-logo.png")
async def logo():
    logo_file = BASE_DIR / "socialpulse-logo.png"

    if not logo_file.exists():
        raise HTTPException(
            status_code=404,
            detail="socialpulse-logo.png not found."
        )

    return FileResponse(logo_file)


@app.get("/api/model-status")
async def model_status():

    classes = []

    if sentiment_model is not None:

        try:

            classes = [
                str(x)
                for x in sentiment_model.classes_
            ]

        except Exception:

            classes = []

    return {
        "model_loaded": MODEL_LOADED,
        "model": "bow_sentiment_model.pkl",
        "vectorizer": "bow_Vectorizer.pkl",
        "classes": classes
    }


@app.post("/api/inspect")
async def inspect_csv(
    file: UploadFile = File(...)
):

    try:

        content = await file.read()

        df = pd.read_csv(
            io.BytesIO(content)
        )

    except Exception as e:

        raise HTTPException(
            status_code=400,
            detail=f"Could not read CSV: {e}"
        )

    columns = []

    for column in df.columns:

        column_name = str(column).strip()

        columns.append({
            "name": column_name
        })

    return {
        "filename": file.filename,
        "rows": len(df),
        "columns": columns,
        "mapping_options": [
            {
                "value": key,
                "label": label
            }
            for key, label
            in ALLOWED_FIELDS.items()
        ] + [
            {
                "value": "OTHER",
                "label": "Other"
            }
        ]
    }


def validate_mapping(
    mapping,
    dataframe
):

    if not isinstance(
        mapping,
        dict
    ):

        raise ValueError(
            "Invalid mapping."
        )

    cleaned_mapping = {}

    for field in ALLOWED_FIELDS:

        column = mapping.get(field)

        if column is None:
            continue

        if column == "":
            continue

        if column not in dataframe.columns:

            raise ValueError(
                f"Column '{column}' does not exist."
            )

        cleaned_mapping[field] = column

    if "TEXT" not in cleaned_mapping:

        raise ValueError(
            "Please map one column as Post Text."
        )

    used_columns = {}

    for field, column in cleaned_mapping.items():

        if column in used_columns:

            previous_field = used_columns[column]

            raise ValueError(
                f"Column '{column}' cannot be "
                f"mapped to both "
                f"'{previous_field}' and "
                f"'{field}'."
            )

        used_columns[column] = field

    return cleaned_mapping


@app.post("/api/analyze")
async def analyze(
    file: UploadFile = File(...),
    mapping_json: str = Form(...),
    date_order: str = Form("auto"),
    session_id: str = Header(None) # ADDED SESSION ID
):
    if not session_id:
        raise HTTPException(
            status_code=400, 
            detail="Session ID is missing in headers."
        )

    if date_order not in ("auto", "day", "month"):
        date_order = "auto"

    if not MODEL_LOADED:
        raise HTTPException(
            status_code=500,
            detail="Sentiment model is not loaded."
        )

    try:
        content = await file.read()
        df = pd.read_csv(io.BytesIO(content))

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Could not read CSV: {e}"
        )

    try:
        raw_mapping = json.loads(mapping_json)
        mapping = validate_mapping(raw_mapping, df)

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    try:
        analytics = run_analysis(
            df=df,
            mapping=mapping,
            vectorizer=vectorizer,
            sentiment_model=sentiment_model,
            preprocess_text=preprocess_text,
            date_order=date_order
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Analysis failed: {e}"
        )

    report_id = str(uuid.uuid4())

    report = {
        "id": report_id,
        "filename": file.filename,
        "rows": len(df),
        "mapping": mapping,
        "analytics": analytics
    }

    # ISOLATE REPORT SAVING BY SESSION ID
    if session_id not in user_reports:
        user_reports[session_id] = []
        
    user_reports[session_id].append(report)

    return report


@app.get("/api/reports")
async def get_reports(session_id: str = Header(None)): # ADDED SESSION ID

    # RETURN EMPTY LIST IF NO SESSION DATA EXISTS FOR THIS USER
    if not session_id or session_id not in user_reports:
        return []

    return [
        {
            "id": report["id"],
            "filename": report["filename"],
            "rows": report["rows"]
        }
        for report in user_reports[session_id]
    ]


@app.get("/api/reports/{report_id}")
async def get_report(
    report_id: str,
    session_id: str = Header(None) # ADDED SESSION ID
):
    
    if not session_id or session_id not in user_reports:
        raise HTTPException(
            status_code=404,
            detail="Report not found."
        )

    # SEARCH ONLY IN THE USER'S OWN REPORTS
    for report in user_reports[session_id]:

        if report["id"] == report_id:
            return report

    raise HTTPException(
        status_code=404,
        detail="Report not found."
    )


@app.get("/api/reports/{report_id}/insights/{section}")
async def get_report_insights(
    report_id: str,
    section: str,
    session_id: str = Header(None)
):

    if not session_id or session_id not in user_reports:
        raise HTTPException(
            status_code=404,
            detail="Report not found."
        )

    for report in user_reports[session_id]:

        if report["id"] == report_id:

            try:
                return build_insights(
                    section,
                    report
                )

            except ValueError as e:
                raise HTTPException(
                    status_code=404,
                    detail=str(e)
                )

    raise HTTPException(
        status_code=404,
        detail="Report not found."
    )


def pdf_paragraph(
    text,
    style
):
    return Paragraph(
        str(text),
        style
    )


def pdf_table(
    data,
    col_widths=None
):

    table = Table(
        data,
        colWidths=col_widths,
        repeatRows=1
    )

    table.setStyle(
        TableStyle([
            (
                "BACKGROUND",
                (0, 0),
                (-1, 0),
                colors.HexColor("#123047")
            ),
            (
                "TEXTCOLOR",
                (0, 0),
                (-1, 0),
                colors.HexColor("#22d3ee")
            ),
            (
                "FONTNAME",
                (0, 0),
                (-1, 0),
                "Helvetica-Bold"
            ),
            (
                "FONTNAME",
                (0, 1),
                (-1, -1),
                "Helvetica"
            ),
            (
                "FONTSIZE",
                (0, 0),
                (-1, -1),
                8
            ),
            (
                "TEXTCOLOR",
                (0, 1),
                (-1, -1),
                colors.HexColor("#1f2937")
            ),
            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.4,
                colors.HexColor("#b7c9d3")
            ),
            (
                "BACKGROUND",
                (0, 1),
                (-1, -1),
                colors.HexColor("#f7fbfd")
            ),
            (
                "VALIGN",
                (0, 0),
                (-1, -1),
                "MIDDLE"
            ),
            (
                "TOPPADDING",
                (0, 0),
                (-1, -1),
                6
            ),
            (
                "BOTTOMPADDING",
                (0, 0),
                (-1, -1),
                6
            )
        ])
    )

    return table


def _axis_maximum(value):
    """
    Pick a chart maximum so the four grid steps are whole, tidy numbers
    (for example 12 -> 0, 3, 6, 9, 12 or 280 -> 0, 70, 140, 210, 280).
    """

    needed = max(value, 1) / 4

    step = 1
    magnitude = 1

    while True:

        for factor in (1, 2, 3, 4, 5, 6, 8, 10):

            step = factor * magnitude

            if step >= needed:
                return step * 4

        magnitude *= 10


def pdf_line_chart(
    labels,
    series,
    width=510,
    height=200
):
    """
    Draw a line chart with reportlab graphics (no extra dependencies).

    series: list of {"name": str, "values": [numbers], "color": "#rrggbb"}
    """

    left = 42
    right = 12
    top = 10
    bottom = 30

    show_legend = len(series) > 1

    if show_legend:
        height += 18

    drawing = Drawing(width, height)

    plot_left = left
    plot_right = width - right
    plot_bottom = bottom + (18 if show_legend else 0)
    plot_top = height - top

    plot_width = plot_right - plot_left
    plot_height = plot_top - plot_bottom

    maximum = _axis_maximum(
        max(
            [
                value
                for item in series
                for value in item["values"]
            ] + [1]
        )
    )

    def x_at(index):

        if len(labels) <= 1:
            return plot_left + plot_width / 2

        return (
            plot_left
            + index * plot_width / (len(labels) - 1)
        )

    def y_at(value):

        return plot_bottom + plot_height * value / maximum

    # grid lines and y-axis labels
    for step in range(5):

        value = maximum * step / 4
        y = y_at(value)

        drawing.add(
            Line(
                plot_left,
                y,
                plot_right,
                y,
                strokeColor=colors.HexColor("#e2e8f0"),
                strokeWidth=0.5
            )
        )

        drawing.add(
            String(
                plot_left - 5,
                y - 3,
                f"{value:,.0f}",
                fontSize=7,
                fontName="Helvetica",
                fillColor=colors.HexColor("#64748b"),
                textAnchor="end"
            )
        )

    drawing.add(
        Line(
            plot_left,
            plot_bottom,
            plot_right,
            plot_bottom,
            strokeColor=colors.HexColor("#94a3b8"),
            strokeWidth=0.8
        )
    )

    # x-axis labels (about six, evenly spaced)
    tick_count = min(len(labels), 6)

    for tick in range(tick_count):

        index = (
            0
            if tick_count == 1
            else round(tick * (len(labels) - 1) / (tick_count - 1))
        )

        anchor = (
            "start" if tick == 0 and tick_count > 1
            else "end" if tick == tick_count - 1 and tick_count > 1
            else "middle"
        )

        drawing.add(
            String(
                x_at(index),
                plot_bottom - 12,
                str(labels[index]),
                fontSize=7,
                fontName="Helvetica",
                fillColor=colors.HexColor("#64748b"),
                textAnchor=anchor
            )
        )

    # data lines
    for item in series:

        color = colors.HexColor(item["color"])

        points = []

        for index, value in enumerate(item["values"]):
            points.extend([x_at(index), y_at(value)])

        if len(item["values"]) == 1:

            drawing.add(
                Circle(
                    points[0],
                    points[1],
                    2.5,
                    fillColor=color,
                    strokeColor=color
                )
            )

        else:

            drawing.add(
                PolyLine(
                    points,
                    strokeColor=color,
                    strokeWidth=1.6
                )
            )

    # legend
    if show_legend:

        cursor = plot_left

        for item in series:

            name = str(item["name"])

            if len(name) > 16:
                name = name[:15] + "…"

            drawing.add(
                Rect(
                    cursor,
                    6,
                    7,
                    7,
                    fillColor=colors.HexColor(item["color"]),
                    strokeColor=None
                )
            )

            drawing.add(
                String(
                    cursor + 11,
                    7,
                    name,
                    fontSize=7.5,
                    fontName="Helvetica",
                    fillColor=colors.HexColor("#334155")
                )
            )

            cursor += 11 + stringWidth(
                name,
                "Helvetica",
                7.5
            ) + 14

    return drawing


def build_pdf_report(report):

    buffer = io.BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=15 * mm,
        leftMargin=15 * mm,
        topMargin=15 * mm,
        bottomMargin=15 * mm
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "SocialPulseTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=22,
        leading=26,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#0e7490"),
        spaceAfter=8
    )

    subtitle_style = ParagraphStyle(
        "SocialPulseSubtitle",
        parent=styles["Normal"],
        fontSize=10,
        leading=14,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#64748b"),
        spaceAfter=18
    )

    section_style = ParagraphStyle(
        "SocialPulseSection",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=15,
        leading=18,
        textColor=colors.HexColor("#0e7490"),
        spaceBefore=12,
        spaceAfter=8
    )

    body_style = ParagraphStyle(
        "SocialPulseBody",
        parent=styles["BodyText"],
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#334155"),
        spaceAfter=5
    )

    small_style = ParagraphStyle(
        "SocialPulseSmall",
        parent=styles["BodyText"],
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#64748b"),
        spaceAfter=3
    )

    story = []

    analytics = report.get(
        "analytics",
        {}
    )

    overview = analytics.get(
        "overview"
    )

    sentiment = analytics.get(
        "sentiment"
    )

    demographics = analytics.get(
        "demographics"
    )

    topics = analytics.get(
        "topics"
    )

    influence = analytics.get(
        "influence"
    )

    timeline = analytics.get(
        "timeline"
    )

    generated_at = datetime.now().strftime(
        "%d %B %Y, %I:%M:%S %p"
    )

    story.append(
        Paragraph(
            "SocialPulse AI",
            title_style
        )
    )

    story.append(
        Paragraph(
            "Social Media Analytics Report",
            subtitle_style
        )
    )

    metadata = [
        [
            "Dataset",
            str(
                report.get(
                    "filename",
                    "Uploaded Dataset"
                )
            )
        ],
        [
            "Rows Analyzed",
            str(
                report.get(
                    "rows",
                    0
                )
            )
        ],
        [
            "Generated",
            generated_at
        ]
    ]

    metadata_table = Table(
        metadata,
        colWidths=[
            38 * mm,
            132 * mm
        ]
    )

    metadata_table.setStyle(
        TableStyle([
            (
                "BACKGROUND",
                (0, 0),
                (0, -1),
                colors.HexColor("#e0f7fa")
            ),
            (
                "FONTNAME",
                (0, 0),
                (0, -1),
                "Helvetica-Bold"
            ),
            (
                "FONTNAME",
                (1, 0),
                (1, -1),
                "Helvetica"
            ),
            (
                "TEXTCOLOR",
                (0, 0),
                (-1, -1),
                colors.HexColor("#334155")
            ),
            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.4,
                colors.HexColor("#cbd5e1")
            ),
            (
                "FONTSIZE",
                (0, 0),
                (-1, -1),
                9
            ),
            (
                "TOPPADDING",
                (0, 0),
                (-1, -1),
                7
            ),
            (
                "BOTTOMPADDING",
                (0, 0),
                (-1, -1),
                7
            )
        ])
    )

    story.append(
        metadata_table
    )

    story.append(
        Spacer(
            1,
            10
        )
    )

    # OVERVIEW
    if overview is not None:

        story.append(
            Paragraph(
                "1. Overview",
                section_style
            )
        )

        overview_data = [
            ["Metric", "Value"],
            [
                "Total Posts",
                str(
                    overview.get(
                        "total_posts",
                        0
                    )
                )
            ],
            [
                "Total Users",
                str(
                    overview.get(
                        "total_users"
                    )
                    if overview.get(
                        "total_users"
                    ) is not None
                    else "Not mapped"
                )
            ],
            [
                "Mapped Fields",
                str(
                    len(
                        report.get(
                            "mapping",
                            {}
                        )
                    )
                )
            ]
        ]

        story.append(
            pdf_table(
                overview_data,
                [
                    65 * mm,
                    105 * mm
                ]
            )
        )

    # SENTIMENT
    if sentiment is not None:

        story.append(
            Paragraph(
                "2. Sentiment Analysis",
                section_style
            )
        )

        sentiment_data = [
            ["Sentiment", "Count", "Percentage"],
            [
                "Positive",
                str(
                    sentiment.get(
                        "positive",
                        0
                    )
                ),
                f"{sentiment.get('positive_percentage', 0)}%"
            ],
            [
                "Negative",
                str(
                    sentiment.get(
                        "negative",
                        0
                    )
                ),
                f"{sentiment.get('negative_percentage', 0)}%"
            ],
            [
                "Neutral",
                str(
                    sentiment.get(
                        "neutral",
                        0
                    )
                ),
                f"{sentiment.get('neutral_percentage', 0)}%"
            ],
            [
                "Total",
                str(
                    sentiment.get(
                        "total",
                        0
                    )
                ),
                "100%"
            ]
        ]

        story.append(
            pdf_table(
                sentiment_data,
                [
                    65 * mm,
                    52 * mm,
                    53 * mm
                ]
            )
        )

    # DEMOGRAPHICS
    if demographics is not None:

        story.append(
            Paragraph(
                "3. Demographics",
                section_style
            )
        )

        if demographics.get("age"):

            story.append(
                Paragraph(
                    "Age Distribution",
                    body_style
                )
            )

            age_data = [
                ["Age Group", "Count"]
            ]

            for item in demographics["age"]:

                age_data.append([
                    str(
                        item.get(
                            "name",
                            ""
                        )
                    ),
                    str(
                        item.get(
                            "count",
                            0
                        )
                    )
                ])

            story.append(
                pdf_table(
                    age_data,
                    [
                        100 * mm,
                        70 * mm
                    ]
                )
            )

            story.append(
                Spacer(
                    1,
                    6
                )
            )

        if demographics.get("gender"):

            story.append(
                Paragraph(
                    "Gender Distribution",
                    body_style
                )
            )

            gender_data = [
                ["Gender", "Count"]
            ]

            for item in demographics["gender"]:

                gender_data.append([
                    str(
                        item.get(
                            "name",
                            ""
                        )
                    ),
                    str(
                        item.get(
                            "count",
                            0
                        )
                    )
                ])

            story.append(
                pdf_table(
                    gender_data,
                    [
                        100 * mm,
                        70 * mm
                    ]
                )
            )

            story.append(
                Spacer(
                    1,
                    6
                )
            )

        if demographics.get("location"):

            story.append(
                Paragraph(
                    "Top Locations",
                    body_style
                )
            )

            location_data = [
                ["Location", "Count"]
            ]

            for item in demographics["location"]:

                location_data.append([
                    str(
                        item.get(
                            "name",
                            ""
                        )
                    ),
                    str(
                        item.get(
                            "count",
                            0
                        )
                    )
                ])

            story.append(
                pdf_table(
                    location_data,
                    [
                        100 * mm,
                        70 * mm
                    ]
                )
            )

    # TOPICS
    if topics is not None:

        story.append(
            Paragraph(
                "4. Trending Topics / Narratives",
                section_style
            )
        )

        topic_data = [
            ["Topic / Entity", "Count"]
        ]

        for item in topics.get(
            "topics",
            []
        ):

            topic_data.append([
                str(
                    item.get(
                        "name",
                        ""
                    )
                ),
                str(
                    item.get(
                        "count",
                        0
                    )
                )
            ])

        if len(topic_data) > 1:

            story.append(
                pdf_table(
                    topic_data,
                    [
                        100 * mm,
                        70 * mm
                    ]
                )
            )

    # INFLUENCE
    if influence is not None:

        story.append(
            Paragraph(
                "5. Influence / Network Analysis",
                section_style
            )
        )

        if influence.get("followers"):

            followers = influence["followers"]

            follower_data = [
                ["Follower Metric", "Value"],
                [
                    "Total Followers",
                    f"{followers.get('total', 0):,.2f}"
                ],
                [
                    "Average Followers",
                    f"{followers.get('average', 0):,.2f}"
                ]
            ]

            story.append(
                pdf_table(
                    follower_data,
                    [
                        100 * mm,
                        70 * mm
                    ]
                )
            )

            story.append(
                Spacer(
                    1,
                    7
                )
            )

        edges = influence.get(
            "edges",
            []
        )

        if edges:

            edge_data = [
                [
                    "Source",
                    "Target",
                    "Mentions"
                ]
            ]

            for edge in edges:

                edge_data.append([
                    str(
                        edge.get(
                            "source",
                            ""
                        )
                    ),
                    str(
                        edge.get(
                            "target",
                            ""
                        )
                    ),
                    str(
                        edge.get(
                            "mentions",
                            0
                        )
                    )
                ])

            story.append(
                Paragraph(
                    "Top Influence Connections",
                    body_style
                )
            )

            story.append(
                pdf_table(
                    edge_data,
                    [
                        62 * mm,
                        62 * mm,
                        46 * mm
                    ]
                )
            )

    # TREND ANALYSIS
    if timeline:

        unit = timeline.get("granularity", "day")

        order_text = {
            "day": "day-first",
            "month": "month-first",
            "ambiguous": "day-first (assumed)"
        }.get(timeline.get("date_order"))

        trend_data = [
            ["Trend Metric", "Value"],
            [
                "Period",
                f"{timeline.get('start', '')} to "
                f"{timeline.get('end', '')}"
            ],
            [
                "Grouped By",
                unit.capitalize()
            ],
            [
                "Posts With Valid Date",
                f"{int(timeline.get('valid_rows', 0)):,}"
            ],
            [
                "Posts Without Valid Date",
                f"{int(timeline.get('invalid_rows', 0)):,}"
            ]
        ]

        if order_text:
            trend_data.append(
                ["Date Order", order_text]
            )

        # heading + summary table stay on the same page
        story.append(
            KeepTogether([
                Paragraph(
                    "6. Trend Analysis",
                    section_style
                ),
                pdf_table(
                    trend_data,
                    [
                        100 * mm,
                        70 * mm
                    ]
                ),
                Spacer(1, 8)
            ])
        )

        labels = timeline.get("labels") or []

        story.append(
            KeepTogether([
                Paragraph(
                    "Overall Activity Trend",
                    body_style
                ),
                pdf_line_chart(
                    labels,
                    [{
                        "name": "Posts",
                        "values": timeline.get("counts") or [],
                        "color": "#0891b2"
                    }]
                )
            ])
        )

        sentiment_series = timeline.get("sentiment")

        if sentiment_series:

            story.append(
                KeepTogether([
                    Paragraph(
                        "Sentiment Trend",
                        body_style
                    ),
                    pdf_line_chart(
                        labels,
                        [
                            {
                                "name": "Positive",
                                "values": sentiment_series.get("positive", []),
                                "color": "#14b8a6"
                            },
                            {
                                "name": "Negative",
                                "values": sentiment_series.get("negative", []),
                                "color": "#f97316"
                            },
                            {
                                "name": "Neutral",
                                "values": sentiment_series.get("neutral", []),
                                "color": "#38bdf8"
                            }
                        ]
                    )
                ])
            )

        topic_series = timeline.get("topics")

        if topic_series:

            palette = [
                "#0891b2",
                "#8b5cf6",
                "#f97316",
                "#14b8a6",
                "#ec4899"
            ]

            story.append(
                KeepTogether([
                    Paragraph(
                        "Topic Trend",
                        body_style
                    ),
                    pdf_line_chart(
                        labels,
                        [
                            {
                                "name": name,
                                "values": values,
                                "color": palette[i % len(palette)]
                            }
                            for i, (name, values)
                            in enumerate(topic_series.items())
                        ]
                    )
                ])
            )

        try:

            findings = build_insights(
                "trend",
                report
            )["insights"]

        except Exception:

            findings = []

        if findings:

            story.append(
                Paragraph(
                    "Key Findings",
                    body_style
                )
            )

            for finding in findings:

                story.append(
                    Paragraph(
                        "&bull; " + xml_escape(
                            str(finding.get("text", ""))
                        ),
                        body_style
                    )
                )

    story.append(
        Spacer(
            1,
            16
        )
    )

    story.append(
        Paragraph(
            "Generated by SocialPulse AI",
            small_style
        )
    )

    document.build(
        story
    )

    buffer.seek(0)

    return buffer


@app.get("/api/reports/{report_id}/pdf")
async def download_report_pdf(
    report_id: str,
    session_id: str = Header(None) # ADDED SESSION ID
):

    if not session_id or session_id not in user_reports:
        raise HTTPException(
            status_code=404,
            detail="Report not found."
        )

    # SEARCH ONLY IN THE USER'S OWN REPORTS
    for report in user_reports[session_id]:

        if report["id"] == report_id:

            pdf_buffer = build_pdf_report(
                report
            )

            filename = (
                f"SocialPulse_Report_"
                f"{report_id[:8]}.pdf"
            )

            return StreamingResponse(
                pdf_buffer,
                media_type="application/pdf",
                headers={
                    "Content-Disposition":
                        f'attachment; filename="{filename}"'
                }
            )

    raise HTTPException(
        status_code=404,
        detail="Report not found."
    )


@app.get("/api/health")
async def health():

    return {
        "status": "ok",
        "model_loaded": MODEL_LOADED
    }