"""Create a labeled, aligned frame-and-patch comparison without matplotlib."""

import argparse
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
COLORS = ((226, 67, 49), (33, 131, 195))


def parse_roi(value):
    try:
        values = tuple(int(v) for v in value.split(','))
    except ValueError as exc:
        raise argparse.ArgumentTypeError('ROI must be x,y,width,height in pixels') from exc
    if len(values) != 4 or values[0] < 0 or values[1] < 0 or min(values[2:]) <= 0:
        raise argparse.ArgumentTypeError('ROI must be x,y,width,height with nonnegative origin and positive size')
    return values


def parse_method(value):
    if '=' not in value:
        raise argparse.ArgumentTypeError('Method must be LABEL=FRAME_DIRECTORY')
    label, directory = value.split('=', 1)
    if not label.strip() or not directory.strip():
        raise argparse.ArgumentTypeError('Method label and directory must not be empty')
    return label.strip(), Path(directory.strip())


def find_frame(directory, index):
    if not directory.is_dir():
        raise ValueError(f'Frame directory does not exist: {directory}')
    files = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if index < 1 or index > len(files):
        raise ValueError(f'{directory} has {len(files)} images; index {index} is out of range')
    return files[index - 1]


def fit_size(width, height, max_width, max_height):
    scale = min(max_width / width, max_height / height)
    return max(1, round(width * scale)), max(1, round(height * scale))


def get_font(size):
    for path in ('DejaVuSans.ttf', 'arial.ttf', 'C:/Windows/Fonts/arial.ttf',
                 '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def centered_text(draw, text, x, y, width, font, fill):
    # Long names wrap to multiple lines rather than colliding with other columns.
    words, lines, line = text.split(), [], ''
    for word in words:
        candidate = f'{line} {word}'.strip()
        if line and draw.textbbox((0, 0), candidate, font=font)[2] > width:
            lines.append(line)
            line = word
        else:
            line = candidate
    if line:
        lines.append(line)
    for line in lines:
        box = draw.textbbox((0, 0), line, font=font)
        line_width, line_height = box[2] - box[0], box[3] - box[1]
        draw.text((x + max(0, (width - line_width) / 2), y), line, font=font, fill=fill)
        y += line_height + 5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gt', required=True, type=Path, help='Ground-truth frame directory')
    parser.add_argument('--reference-label', default='Ground truth',
                        help='First-column label, e.g. Bicubic reference when there is no ground truth')
    parser.add_argument('--method', action='append', type=parse_method, required=True,
                        help='LABEL=frame_directory; repeat for each method')
    parser.add_argument('--index', type=int, default=1, help='1-based position after lexicographic sorting')
    parser.add_argument('--roi', action='append', type=parse_roi,
                        help='x,y,width,height in HR pixels; repeat at most twice; default is centered quarter')
    parser.add_argument('--output', required=True, type=Path, help='New output PNG path')
    parser.add_argument('--panel-width', type=int, default=350, help='Width per method column, default 350')
    args = parser.parse_args()
    if args.index < 1 or not 180 <= args.panel_width <= 1000:
        parser.error('--index must be positive and --panel-width must be between 180 and 1000')
    if args.roi and len(args.roi) > 2:
        parser.error('Provide at most two --roi values')
    if args.output.suffix.lower() != '.png':
        parser.error('--output must end in .png')
    if args.output.exists():
        raise FileExistsError(f'Refusing to overwrite: {args.output}')

    sources = [(args.reference_label, args.gt), *args.method]
    frames = []
    for label, directory in sources:
        frame_path = find_frame(directory, args.index)
        with Image.open(frame_path) as image:
            frames.append((label, frame_path, image.convert('RGB')))
    width, height = frames[0][2].size
    if any(image.size != (width, height) for _, _, image in frames):
        raise ValueError('All GT and method frames must have identical HR dimensions')
    rois = args.roi or [(width // 4, height // 4, max(1, width // 2), max(1, height // 2))]
    for x, y, w, h in rois:
        if x + w > width or y + h > height:
            raise ValueError(f'ROI {(x, y, w, h)} exceeds image dimensions {(width, height)}')

    panel_width = args.panel_width
    margin, gap = 18, 14
    header_height, footer_height = 70, 48
    overview_height = min(360, math.ceil(panel_width * height / width))
    patch_height = 260
    row_gap = 24
    canvas_width = 2 * margin + len(frames) * panel_width + (len(frames) - 1) * gap
    canvas_height = (margin + header_height + overview_height + row_gap
                     + len(rois) * (patch_height + row_gap) + footer_height)
    canvas = Image.new('RGB', (canvas_width, canvas_height), 'white')
    draw = ImageDraw.Draw(canvas)
    label_font, note_font = get_font(20), get_font(15)
    overview_y = margin + header_height
    patch_start = overview_y + overview_height + row_gap

    for col, (label, _, frame) in enumerate(frames):
        x0 = margin + col * (panel_width + gap)
        centered_text(draw, label, x0, margin + 6, panel_width, label_font, '#17212d')
        ow, oh = fit_size(width, height, panel_width, overview_height)
        overview = frame.resize((ow, oh), Image.Resampling.LANCZOS)
        ox, oy = x0 + (panel_width - ow) // 2, overview_y + (overview_height - oh) // 2
        canvas.paste(overview, (ox, oy))
        for i, (x, y, w, h) in enumerate(rois):
            # Drawing coordinates follow the independently resized overview axes.
            box = (ox + round(x * ow / width), oy + round(y * oh / height),
                   ox + round((x + w) * ow / width) - 1,
                   oy + round((y + h) * oh / height) - 1)
            draw.rectangle(box, outline=COLORS[i], width=3)
        for i, (x, y, w, h) in enumerate(rois):
            patch = frame.crop((x, y, x + w, y + h))
            pw, ph = fit_size(w, h, panel_width - 6, patch_height - 6)
            patch = patch.resize((pw, ph), Image.Resampling.NEAREST)
            px = x0 + (panel_width - pw) // 2
            py = patch_start + i * (patch_height + row_gap) + (patch_height - ph) // 2
            canvas.paste(patch, (px, py))
            draw.rectangle((px - 2, py - 2, px + pw + 1, py + ph + 1), outline=COLORS[i], width=2)

    details = f'Frame position {args.index}; ROI in HR pixels: ' + ' | '.join(
        f'{i + 1}: ({x},{y},{w},{h})' for i, (x, y, w, h) in enumerate(rois))
    centered_text(draw, details, margin, canvas_height - footer_height, canvas_width - 2 * margin,
                  note_font, '#435163')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output)
    print(f'Saved {args.output}: {width}x{height} source, {len(frames)} columns')
    for label, file, _ in frames:
        print(f'  {label}: {file}')


if __name__ == '__main__':
    main()
