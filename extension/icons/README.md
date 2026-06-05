# Extension icons

The extension expects three PNG icons:

- `icon16.png`  (16x16)
- `icon48.png`  (48x48)
- `icon128.png` (128x128)

A vector source is provided in `icon.svg`. Generate the PNGs with
ImageMagick, Inkscape, or any online converter.

Example with ImageMagick:

```bash
magick convert -background none -resize 16x16   icon.svg icon16.png
magick convert -background none -resize 48x48   icon.svg icon48.png
magick convert -background none -resize 128x128 icon.svg icon128.png
```

If you do not have icons, the extension still works; the browser will
use a default placeholder.
