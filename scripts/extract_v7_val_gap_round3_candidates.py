"""Extract a sparse, traceable val-gap candidate set from two independent DVIDS sources."""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "datasets" / "_staging" / "v7_val_gap_round3_candidates"
REPORT = ROOT / "reports" / "data_expansion_v7_review" / "v7_val_gap_round3_candidates"

IOWA_VIDEO = ROOT / "datasets" / "_staging" / "dvids_val_gap_candidates" / "videos" / "DOD_109697644.mp4"
MCWSS_URL = "https://d34w7g4gy10iej.cloudfront.net/video/2305/DOD_109610642/DOD_109610642.mp4"

SAMPLES = [
    # Sparse close-up passive-float sequence from the Iowa B-roll.
    *(('DOD_109697644', t, 'passive_drowning') for t in (57.00, 57.75, 58.50, 59.25, 60.00, 60.75)),
    # Active-swimming hard negatives from the same production, sampled sparsely.
    *(('DOD_109697644', t, 'swimming') for t in (84.50, 86.50, 88.75, 90.75, 92.75, 94.75, 96.75, 98.50)),
    # MCWSS first rescue demonstration. Times are exact source-video timestamps,
    # not the keyframe-shifted local segment timestamps used during coarse review.
    *(('DOD_109610642', t, 'passive_drowning') for t in (219.50, 230.00, 232.50, 235.00, 236.50, 243.00, 245.00, 246.50)),
    # MCWSS overhead/collar-tow rescue demonstration, avoiding instructional overlays.
    *(('DOD_109610642', t, 'passive_drowning') for t in (1062.50, 1065.00, 1075.00, 1077.50, 1084.00, 1086.50, 1089.00, 1091.50)),
]

SOURCE_META = {
    'DOD_109697644': {
        'production_group': 'IowaCWST_2023_Oliver',
        'page_url': 'https://www.dvidshub.net/video/886483/iowa-guard-soldiers-conduct-combat-water-survival-training',
        'media_url': 'https://d34w7g4gy10iej.cloudfront.net/video/2306/DOD_109697644/DOD_109697644.mp4',
        'source_video_sha256': 'E8D96FD8A4A42D2E5F5584FD1287B1C8F0426471F534EBD621203AF9D28804CA',
        'rights_page_marking': 'PUBLIC DOMAIN',
    },
    'DOD_109610642': {
        'production_group': 'MCWSS_Rescues_2023',
        'page_url': 'https://www.dvidshub.net/video/881812/mcwss-rescues',
        'media_url': MCWSS_URL,
        'source_video_sha256': 'not_computed_full_remote_video; archived_page_and_downloaded_segment_hashes_available',
        'rights_page_marking': 'PUBLIC DOMAIN',
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest().upper()


def extract_local(timestamp: float, target: Path) -> None:
    capture = cv2.VideoCapture(str(IOWA_VIDEO))
    capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000.0)
    ok, frame = capture.read()
    capture.release()
    if not ok or not cv2.imwrite(str(target), frame, [cv2.IMWRITE_JPEG_QUALITY, 96]):
        raise RuntimeError(f'Could not extract Iowa frame at {timestamp:.2f}s')


def extract_remote(timestamp: float, target: Path) -> None:
    subprocess.run(
        [
            'ffmpeg', '-hide_banner', '-loglevel', 'error', '-ss', f'{timestamp:.3f}',
            '-i', MCWSS_URL, '-frames:v', '1', '-q:v', '2', '-y', str(target),
        ],
        check=True,
    )


def main() -> None:
    if OUTPUT.exists() or REPORT.exists():
        raise FileExistsError('Round-3 candidate outputs exist; refusing to overwrite')
    images = OUTPUT / 'images'
    images.mkdir(parents=True)
    REPORT.mkdir(parents=True)

    rows = []
    for index, (source_id, timestamp, routing_class) in enumerate(SAMPLES):
        name = f'gap3_{index:03d}_{source_id}_{timestamp:010.3f}.jpg'
        target = images / name
        if source_id == 'DOD_109697644':
            extract_local(timestamp, target)
        else:
            extract_remote(timestamp, target)
        image = cv2.imread(str(target))
        if image is None:
            raise OSError(target)
        height, width = image.shape[:2]
        meta = SOURCE_META[source_id]
        rows.append({
            'candidate_index': index,
            'source_id': source_id,
            'production_group': meta['production_group'],
            'timestamp_s': f'{timestamp:.3f}',
            'routing_class': routing_class,
            'page_url': meta['page_url'],
            'media_url': meta['media_url'],
            'rights_page_marking': meta['rights_page_marking'],
            'source_video_sha256': meta['source_video_sha256'],
            'image': target.relative_to(ROOT).as_posix(),
            'width': width,
            'height': height,
            'image_sha256': sha256(target),
            'annotation_status': 'extracted_pending_object_annotation_and_visual_qa',
            'training_status': 'not_trainable',
        })

    fields = list(rows[0])
    with (REPORT / 'candidate_manifest.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        'status': 'extracted_pending_object_annotation_and_visual_qa',
        'images': len(rows),
        'routing_counts': {
            name: sum(row['routing_class'] == name for row in rows)
            for name in ('passive_drowning', 'swimming')
        },
        'production_groups': sorted({row['production_group'] for row in rows}),
        'exact_image_sha256_duplicates': len(rows) - len({row['image_sha256'] for row in rows}),
        'split_intent': 'train_only_after_annotation_audit_and_reference_collision_check',
    }
    (REPORT / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
