"""FastAPI app: PainPoint Scanner dashboard and scan trigger."""

from __future__ import annotations

from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from clustering import build_cluster_records, cluster_pain_points
from database import clear_all, get_clusters_for_dashboard, init_db, insert_cluster, insert_pain_point
from extractor import extract_pain_points
from reddit_scraper import scrape_complaints

load_dotenv()


@asynccontextmanager
async def _lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(title="PainPoint Scanner", lifespan=_lifespan)
templates = Jinja2Templates(directory="templates")


@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    clusters = get_clusters_for_dashboard()
    return templates.TemplateResponse(
        "index.html",
        {"request": request, "clusters": clusters},
    )


@app.get("/scan", response_model=None)
def run_scan() -> RedirectResponse | HTMLResponse:
    try:
        raw = scrape_complaints()
        extracted = extract_pain_points(raw)
        labels, embeddings = cluster_pain_points(extracted)
        records = build_cluster_records(raw, extracted, labels, embeddings)

        clear_all()
        label_to_id: dict[int, int] = {}
        for rec in records:
            cid = insert_cluster(
                rec["cluster_name"],
                rec["frequency"],
                rec["example_complaints"],
            )
            label_to_id[rec["sklearn_label"]] = cid

        for i in range(len(raw)):
            lab = int(labels[i])
            cid = label_to_id.get(lab)
            insert_pain_point(raw[i], extracted[i], cid)
    except Exception as exc:
        return HTMLResponse(
            f"<pre>Scan failed: {exc!r}</pre><p><a href='/'>Back</a></p>",
            status_code=500,
        )

    return RedirectResponse(url="/", status_code=303)
