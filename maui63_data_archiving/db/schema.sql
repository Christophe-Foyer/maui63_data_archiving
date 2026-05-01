-- Schema for images and detections (PostgreSQL).
-- Run this to create tables before using the repository.

-- images: one row per image/frame
CREATE TABLE IF NOT EXISTS images (
  id SERIAL PRIMARY KEY,
  content_hash VARCHAR(64) UNIQUE NOT NULL,
  file_path TEXT,
  width INT,
  height INT,
  gps_lat DOUBLE PRECISION,
  gps_lon DOUBLE PRECISION,
  capture_time TIMESTAMPTZ,
  source TEXT,
  created_at TIMESTAMPTZ DEFAULT NOW()
);

-- detections: one row per detected object
CREATE TABLE IF NOT EXISTS detections (
  id SERIAL PRIMARY KEY,
  image_id INT REFERENCES images(id),
  class_name VARCHAR(64),
  bbox JSONB,
  confidence FLOAT,
  tile_x INT,
  tile_y INT,
  model_version VARCHAR(128),
  created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_detections_image ON detections(image_id);
CREATE INDEX IF NOT EXISTS idx_images_content_hash ON images(content_hash);
CREATE INDEX IF NOT EXISTS idx_images_source ON images(source);
