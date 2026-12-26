"""Silent, auditable H.264 demonstrations rendered from actual immutable frame analysis."""

from contextlib import closing, contextmanager
import json
from pathlib import Path
import subprocess
import sqlite3

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from factoryshield.artifacts import file_sha256


COLORS = {'LOW': (110, 207, 151), 'CAUTION': (244, 195, 91), 'HIGH': (243, 104, 96), 'UNKNOWN': (190, 195, 204)}


def executable():
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


@contextmanager
def encoder(path, fps=30):
    """Stream bounded memory to H.264; discard source audio entirely and fail on encoding errors."""
    path = Path(path)
    with path.with_suffix('.encoding.log').open('wb') as log:
        process = subprocess.Popen([executable(), '-hide_banner', '-loglevel', 'error', '-n', '-f', 'rawvideo',
            '-vcodec', 'rawvideo', '-s', '1920x1080', '-pix_fmt', 'bgr24', '-r', str(fps), '-i', 'pipe:0',
            '-an', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p',
            '-movflags', '+faststart', str(path)], stdin=subprocess.PIPE, stderr=log)
        try:
            yield process.stdin
        finally:
            process.stdin.close()
            if process.wait(timeout=120) != 0:
                raise RuntimeError('H.264 encoding failed; inspect the local encoding log.')


def annotate(frame, payload, name, duration, throughput, *, logo=None):
    """Use recorded IDs, confidence, counts and risk only; blur detected head regions on the exported copy."""
    image = frame.copy()
    for obj in payload['objects']:
        if not obj['observed'] or not obj.get('box'):
            continue
        left, top, right, bottom = obj['box']
        if obj['label'] == 'pedestrian':
            head_bottom = min(bottom, top + max(8, round((bottom - top) * .25)))
            head = image[top:head_bottom, left:right]
            if head.size:
                image[top:head_bottom, left:right] = cv2.GaussianBlur(head, (31, 31), 0)
        pairs = [pair for pair in payload['risk']['pairs'] if obj['id'] in (pair.get('pedestrian_id'), pair.get('hazard_id', pair.get('forklift_id')))]
        levels = [pair['level'] for pair in pairs]
        level = 'HIGH' if 'HIGH' in levels else 'UNKNOWN' if not levels or 'UNKNOWN' in levels else 'CAUTION' if 'CAUTION' in levels else 'LOW'
        color = COLORS[level][::-1]
        cv2.rectangle(image, (left, top), (right, bottom), color, 2, cv2.LINE_AA)
        label = f"{obj['id']} {obj['label'].replace('_', ' ')} {obj['confidence']:.2f}"
        size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .6, 1)[0]
        label_y = max(105, top - 8)
        cv2.rectangle(image, (left, label_y - 24), (min(1919, left + size[0] + 12), label_y + 5), (20, 20, 23), -1)
        cv2.putText(image, label, (left + 5, label_y), cv2.FONT_HERSHEY_SIMPLEX, .6, color, 1, cv2.LINE_AA)
        history = obj.get('trail_px', [])
        for first, second in zip(history, history[1:]):
            if second['frame_number'] == first['frame_number'] + 1:
                cv2.line(image, tuple(map(round, first['pixel'])), tuple(map(round, second['pixel'])), color, 1, cv2.LINE_AA)
        if obj.get('reliable') and obj.get('prediction_pixels'):
            previous = obj['contact_px']
            for prediction in obj['prediction_pixels']:
                point = prediction['pixel']
                cv2.line(image, tuple(map(round, previous)), tuple(map(round, point)), color, 1, cv2.LINE_AA)
                previous = point
    image[:85] = (16, 17, 20)
    image[940:] = (16, 17, 20)
    picture = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(picture)
    font_path = Path('C:/Windows/Fonts/segoeui.ttf')
    font = ImageFont.truetype(str(font_path), 28) if font_path.is_file() else ImageFont.load_default(size=28)
    small = ImageFont.truetype(str(font_path), 23) if font_path.is_file() else ImageFont.load_default(size=23)
    if logo is not None:
        picture.paste(logo, (32, 20), logo if logo.mode == 'RGBA' else None)
    else:
        draw.text((32, 20), 'ForkSight AI', font=font, fill=(255, 73, 29))
    draw.text((380, 24), f'RECORDED / {name} / {payload["timestamp_s"]:05.1f}s', font=small, fill=(220, 224, 232))
    draw.text((1470, 22), f'{payload["risk"]["level"]}  /  RESEARCH', font=font, fill=COLORS[payload['risk']['level']])
    counts = payload.get('counts', {})
    draw.text((32, 955), f"Visible worker tracks  {counts.get('visible_workers', '—')}     Equipment tracks  {counts.get('visible_assets', '—')}     Frame  {payload['frame_number']}", font=font, fill=(230, 233, 237))
    draw.text((1130, 955), f'Measured processing  {throughput:.2f} FPS', font=small, fill=(192, 199, 209))
    geometry = 'Conditional measured-floor estimates; user calibration and footprints remain unverified.' if payload.get('calibration_version') else 'Calibration unavailable: metric distances, motion and conflict predictions withheld.'
    draw.text((32, 1003), geometry, font=small, fill=(192, 199, 209))
    draw.text((32, 1040), 'NVIDIA Physical AI Smart Spaces (2026) · CC BY 4.0 · Edited multi-view demonstration · No source audio', font=small, fill=(151, 160, 174))
    result = cv2.cvtColor(np.asarray(picture), cv2.COLOR_RGB2BGR)
    progress = min(1, payload['timestamp_s'] / duration)
    cv2.line(result, (0, 935), (round(1920 * progress), 935), (29, 73, 255), 4)
    return result


def card(title, lines, *, logo=None):
    picture = Image.new('RGB', (1920, 1080), (16, 17, 20))
    draw = ImageDraw.Draw(picture)
    font_path = Path('C:/Windows/Fonts/segoeui.ttf')
    title_font = ImageFont.truetype(str(font_path), 60) if font_path.is_file() else ImageFont.load_default(size=60)
    body_font = ImageFont.truetype(str(font_path), 32) if font_path.is_file() else ImageFont.load_default(size=32)
    if logo is not None:
        picture.paste(logo, (100, 100), logo if logo.mode == 'RGBA' else None)
    draw.text((100, 320), title, font=title_font, fill=(245, 245, 242))
    for index, line in enumerate(lines):
        draw.text((100, 430 + index * 62), line, font=body_font, fill=(180, 188, 201))
    draw.text((100, 930), 'EXPERIMENTAL RESEARCH  /  UNKNOWN IS NOT SAFE', font=body_font, fill=(255, 111, 78))
    return cv2.cvtColor(np.asarray(picture), cv2.COLOR_RGB2BGR)


def produce(manifest_path, output, dashboard_recording, *, logo_path=None):
    """Produce full-duration evidence footage and two edited videos; require a real dashboard recording."""
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf8'))
    if len(manifest['records']) != 2:
        raise ValueError('This multi-view edit requires exactly two complete camera records.')
    for record in manifest['records']:
        state, metadata = record['session'], record['video']['metadata']
        if (state['status'] != 'completed' or state['processed_frames'] != state['total_frames'] or
                metadata['resolution'] != [1920, 1080] or abs(metadata['fps'] - 30) > .001):
            raise ValueError('This edit requires completed 1920x1080 30 FPS sources; no implicit retiming.')
        if file_sha256(Path(record['source'])) != record['source_sha256']:
            raise ValueError('Source bytes changed since analysis; no demonstration rendered.')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    if not Path(dashboard_recording).is_file():
        raise FileNotFoundError('Record the working dashboard before producing the final demonstration.')
    logo = Image.open(logo_path).convert('RGBA') if logo_path else None
    database = Path(manifest['archive']).resolve() / 'archive.sqlite3'
    montage = output / 'annotated-real-cctv.mp4'
    source_reports = []
    with encoder(montage) as writer:
        for record in manifest['records']:
            capture = cv2.VideoCapture(record['source'])
            state = record['session']
            frames = 0
            with closing(sqlite3.connect(database.as_uri() + '?mode=ro', uri=True)) as connection:
                connection.row_factory = sqlite3.Row
                rows = connection.execute('SELECT number,payload FROM frames WHERE session_id=? ORDER BY number', (state['id'],))
                for row in rows:
                    success, frame = capture.read()
                    if not success or row['number'] != frames + 1:
                        raise ValueError('Source/analysis frame alignment failed; no partial demonstration published.')
                    payload = json.loads(row['payload'])
                    display = annotate(frame, payload, record['video']['name'], record['video']['metadata']['duration_s'],
                                       state['throughput_fps'], logo=logo)
                    writer.write(display.tobytes())
                    frames += 1
            capture.release()
            if frames != state['total_frames']:
                raise ValueError('Not all source frames were rendered.')
            source_reports.append({'source_sha256': record['source_sha256'], 'rendered_frames': frames,
                                   'risk_frames': state['risk_frames'], 'counts': state['latest_counts']})
    cards = [('intro', 4, 'Industrial scenes. Inspectable evidence.', ['Real warehouse CCTV, processed frame by frame.',
        'Anonymous tracks, visible counts and explicit uncertainty.', 'Two real camera views; identities reset at the scene boundary.']),
        ('outro', 6, 'Research you can inspect.', ['V1 supports person and forklift; other classes await reviewed training.',
        'No measured floor calibration: no invented distances or collisions.', 'Source: NVIDIA Physical AI Smart Spaces / CC BY 4.0',
        'github.com/Symmetry7/Forksight-AI'])]
    for name, seconds, title, lines in cards:
        frame = card(title, lines, logo=logo)
        with encoder(output / f'{name}.mp4') as writer:
            for _ in range(seconds * 30):
                writer.write(frame.tobytes())
    dashboard = output / 'dashboard.mp4'
    subprocess.run([executable(), '-hide_banner', '-loglevel', 'error', '-n', '-ss', '2', '-i', str(dashboard_recording),
        '-t', '12', '-an', '-vf', 'scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2,fps=30',
        '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p', str(dashboard)], check=True)
    full = output / 'ForkSight-AI-technical-demo.mp4'
    listing = output / 'technical-concat.txt'
    listing.write_text(''.join(f"file '{path.resolve().as_posix()}'\n" for path in (output / 'intro.mp4', montage, dashboard, output / 'outro.mp4')), encoding='utf8')
    subprocess.run([executable(), '-hide_banner', '-loglevel', 'error', '-n', '-f', 'concat', '-safe', '0',
                    '-i', str(listing), '-c', 'copy', '-movflags', '+faststart', str(full)], check=True)
    social = output / 'ForkSight-AI-social-demo.mp4'
    filters = '[0:v]trim=0:5,setpts=PTS-STARTPTS[a];[0:v]trim=35:45,setpts=PTS-STARTPTS[b];[0:v]trim=95:105,setpts=PTS-STARTPTS[c];[0:v]trim=105:117,setpts=PTS-STARTPTS[d];[1:v]trim=0:12,setpts=PTS-STARTPTS[e];[2:v]trim=0:6,setpts=PTS-STARTPTS[f];[a][b][c][d][e][f]concat=n=6:v=1:a=0[v]'
    subprocess.run([executable(), '-hide_banner', '-loglevel', 'error', '-n', '-i', str(montage), '-i', str(dashboard),
        '-i', str(output / 'outro.mp4'), '-filter_complex', filters, '-map', '[v]', '-an', '-c:v', 'libx264',
        '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(social)], check=True)
    report = {'sources': source_reports, 'audio': 'none; source audio discarded', 'provenance': 'Real publisher-identified warehouse test cameras; edited multi-view sequence',
              'privacy': 'Detected person head regions blurred on exported copies; no biometric identity processing. Missed detections can leave regions unblurred.',
              'accuracy': None, 'videos': []}
    for path in (montage, full, social):
        capture = cv2.VideoCapture(str(path))
        frame_count, fps = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), capture.get(cv2.CAP_PROP_FPS)
        width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        success, _ = capture.read()
        capture.release()
        if not success or (width, height) != (1920, 1080) or not frame_count:
            raise ValueError('Final video failed playback/geometry verification.')
        report['videos'].append({'path': str(path.resolve()), 'sha256': file_sha256(path), 'frames': frame_count,
                                'fps': fps, 'duration_s': frame_count / fps, 'width': width, 'height': height})
    (output / 'production-report.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    return report
