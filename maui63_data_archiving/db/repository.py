"""
CRUD operations for images and detections.
Requires psycopg2-binary for PostgreSQL.
"""

from typing import List, Optional

from maui63_data_archiving.db.schema import SCHEMA_SQL


def _get_connection(uri: str):
    import psycopg2
    return psycopg2.connect(uri)


def init_schema(uri: str) -> None:
    """Create tables if they do not exist."""
    conn = _get_connection(uri)
    try:
        with conn.cursor() as cur:
            cur.execute(SCHEMA_SQL)
        conn.commit()
    finally:
        conn.close()


def insert_image(
    uri: str,
    content_hash: str,
    file_path: Optional[str] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    gps_lat: Optional[float] = None,
    gps_lon: Optional[float] = None,
    capture_time: Optional[str] = None,
    source: Optional[str] = None,
) -> int:
    """Insert an image row. Returns image_id. Uses ON CONFLICT DO NOTHING for hash."""
    conn = _get_connection(uri)
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO images (content_hash, file_path, width, height, gps_lat, gps_lon, capture_time, source)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (content_hash) DO UPDATE SET file_path = EXCLUDED.file_path
                RETURNING id
                """,
                (content_hash, file_path, width, height, gps_lat, gps_lon, capture_time, source),
            )
            row = cur.fetchone()
            conn.commit()
            return row[0] if row else 0
    finally:
        conn.close()


def insert_detections(
    uri: str,
    image_id: int,
    detections: List[dict],
    model_version: Optional[str] = None,
) -> None:
    """Insert detection rows for an image."""
    if not detections:
        return

    conn = _get_connection(uri)
    try:
        with conn.cursor() as cur:
            for det in detections:
                bbox = det.get("bbox", {})
                import json
                bbox_json = json.dumps(bbox)
                cur.execute(
                    """
                    INSERT INTO detections (image_id, class_name, bbox, confidence, tile_x, tile_y, model_version)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        image_id,
                        det.get("class_name", ""),
                        bbox_json,
                        det.get("confidence", 0),
                        det.get("tile_x"),
                        det.get("tile_y"),
                        model_version,
                    ),
                )
        conn.commit()
    finally:
        conn.close()


def insert_detections_batch(
    uri: str,
    results: List[dict],
    source: Optional[str] = None,
    model_version: Optional[str] = None,
) -> None:
    """Insert a batch of inference results (from run_inference)."""
    import json

    conn = _get_connection(uri)
    try:
        with conn.cursor() as cur:
            for r in results:
                content_hash = r.get("content_hash", r["image_id"])
                cur.execute(
                    """
                    INSERT INTO images (content_hash, file_path, width, height, source)
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (content_hash) DO UPDATE SET file_path = EXCLUDED.file_path
                    RETURNING id
                    """,
                    (
                        content_hash,
                        r.get("image_id"),
                        r.get("width"),
                        r.get("height"),
                        source,
                    ),
                )
                row = cur.fetchone()
                img_id = row[0] if row else None

                if img_id and r.get("detections"):
                    for det in r["detections"]:
                        bbox = det.get("bbox", {})
                        cur.execute(
                            """
                            INSERT INTO detections (image_id, class_name, bbox, confidence, model_version)
                            VALUES (%s, %s, %s, %s, %s)
                            """,
                            (
                                img_id,
                                det.get("class_name", ""),
                                json.dumps(bbox),
                                det.get("confidence", 0),
                                model_version,
                            ),
                        )
        conn.commit()
    finally:
        conn.close()


def get_images_with_detections(
    uri: str,
    source: Optional[str] = None,
    limit: Optional[int] = None,
) -> List[dict]:
    """Return images that have at least one detection."""
    conn = _get_connection(uri)
    try:
        with conn.cursor() as cur:
            q = """
                SELECT i.id, i.content_hash, i.file_path, i.width, i.height, i.source
                FROM images i
                INNER JOIN detections d ON d.image_id = i.id
                WHERE 1=1
            """
            params = []
            if source:
                q += " AND i.source = %s"
                params.append(source)
            q += " GROUP BY i.id"
            if limit:
                q += " LIMIT %s"
                params.append(limit)
            cur.execute(q, params or None)
            rows = cur.fetchall()
            return [
                {
                    "id": r[0],
                    "content_hash": r[1],
                    "file_path": r[2],
                    "width": r[3],
                    "height": r[4],
                    "source": r[5],
                }
                for r in rows
            ]
    finally:
        conn.close()
