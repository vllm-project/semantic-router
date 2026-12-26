package classification

import (
	"context"
	"image"
	"math"
	"slices"
)

const (
	// featureMinSamples is the fewest pixels for any score but blur, edge
	// density and small dimensions.
	featureMinSamples = 256
	// featureUniformRange is the widest gray range of a uniform region.
	featureUniformRange = 16
	// featureTileSide is the side of each full-resolution tile.
	featureTileSide = featureImageSide / 4
)

// featureGrid counts every pixel of the image in gx×gy cells, so thin and
// faint marks count at any image size. Cell cx holds the reduced columns x
// with x*gx/w == cx, and cell rows likewise.
type featureGrid struct {
	gx, gy int
	hists  [][256]int
	// side is the full-resolution length of a cell's shorter side.
	side int
}

// newFeatureGrid lays the cells over a w×h reduction of an image of
// width×height pixels.
func newFeatureGrid(w, h, width, height int) *featureGrid {
	gx, gy := max(1, min(8, w/4)), max(1, min(8, h/4))
	return &featureGrid{gx: gx, gy: gy, hists: make([][256]int, gx*gy), side: max(1, min(width/gx, height/gy))}
}

// cells summarizes each cell from its histogram.
func (g *featureGrid) cells() []featureCell {
	cells := make([]featureCell, len(g.hists))
	for i := range g.hists {
		hist := &g.hists[i]
		var cell featureCell
		for _, count := range hist {
			cell.count += count
		}
		median := featureHistogramRank(hist, cell.count, .5)
		cell.median = float64(median)
		cell.near = featureCountWithin(hist, median, featureUniformRange)

		// Grain spreads a plain cell's pixels around its median, and the
		// median absolute deviation gives its level whatever marks the cell
		// holds. Grain all but never reaches four standard deviations.
		deviation, within := 0, hist[median]
		for 2*within < cell.count {
			deviation++
			if median >= deviation {
				within += hist[median-deviation]
			}
			if median+deviation <= 255 {
				within += hist[median+deviation]
			}
		}
		reach := max(featureUniformRange, int(4*1.4826*float64(deviation)))
		cell.marked = 200*(cell.count-cell.near) > cell.count || 4*(cell.count-featureCountWithin(hist, median, reach)) >= g.side
		for _, count := range hist[250:] {
			cell.clip += count
		}
		cells[i] = cell
	}
	// An edge between two plain cells of different grays lies in neither; it
	// marks the cell right of or below it.
	plain := make([]bool, len(cells))
	for i := range cells {
		plain[i] = !cells[i].marked
	}
	edge := func(i, j int) bool {
		return plain[i] && plain[j] && math.Abs(cells[i].median-cells[j].median) > 2*featureUniformRange
	}
	for i := range cells {
		if x, y := i%g.gx, i/g.gx; x > 0 && edge(i, i-1) || y > 0 && edge(i, i-g.gx) {
			cells[i].marked = true
		}
	}
	return cells
}

// featureCountWithin counts the pixels of hist at most reach gray levels from
// bin.
func featureCountWithin(hist *[256]int, bin, reach int) int {
	n := 0
	for _, count := range hist[max(0, bin-reach):min(256, bin+reach+1)] {
		n += count
	}
	return n
}

// featureCell summarizes one cell of the grid: its pixels, those within
// featureUniformRange of the median and those clipped, and whether it holds a
// mark. More than one pixel in 200 off the median marks a cell, and so do
// pixels beyond its grain as many as a quarter of the cell's side, as one thin
// rule across a large cell is.
type featureCell struct {
	median            float64
	count, near, clip int
	marked            bool
}

// featureTile is a full-resolution region at x0, y0 in the image.
type featureTile struct {
	x0, y0, w, h int
	gray         []float64
}

// measureLowContrast reads the range between the 0.1st and 99.9th
// percentiles of the histogram of every pixel. scikit-image's
// is_low_contrast uses the 1st and 99th; narrower tails keep a sparse page's
// text in the range.
func measureLowContrast(features *imageFeatures, hist *[256]int) {
	samples := 0
	for _, count := range hist {
		samples += count
	}
	features.set(featureLowContrast, 1-float64(featureHistogramRank(hist, samples, .999)-featureHistogramRank(hist, samples, .001))/255)
}

// measureGrayQuality scores the reduced grayscale image and the grid of every
// pixel.
func measureGrayQuality(features *imageFeatures, gray []float64, w, h int, grid *featureGrid) {
	blurred := make([]float64, len(gray))
	featureBoxBlur(blurred, make([]float64, len(gray)), gray, w, h)
	measureSkew(features, blurred, w, h)
	var hist [256]int
	for i := range grid.hists {
		for bin, count := range &grid.hists[i] {
			hist[bin] += count
		}
	}
	measureLowContrast(features, &hist)
	measureHistogram(features, &hist, gray, w, h)
	measureGrid(features, grid, gray, w, h)
}

func featureGrayBin(v float64) int {
	return int(min(255, max(0, v+0.5)))
}

// featureHistogramRank returns the bin holding the sample at the given
// fraction of the sorted samples.
func featureHistogramRank(hist *[256]int, n int, fraction float64) int {
	rank := int(fraction * float64(n-1))
	for bin, count := range hist {
		if rank -= count; rank < 0 {
			return bin
		}
	}
	return 255
}

func measureHistogram(features *imageFeatures, hist *[256]int, gray []float64, w, h int) {
	var total, entropy, sum float64
	for _, count := range hist {
		total += float64(count)
	}
	for bin, count := range hist {
		if count > 0 {
			p := float64(count) / total
			entropy -= p * math.Log2(p)
			sum += float64(bin * count)
		}
	}
	features.set(featureGrayscaleEntropy, entropy/8)

	// Otsu's threshold; its separability says whether there are two tones.
	mean := sum / total
	var variance float64
	for bin, count := range hist {
		variance += float64(count) * (float64(bin) - mean) * (float64(bin) - mean)
	}
	variance /= total
	var below, belowSum, best, bestBelow float64
	threshold := 0
	for bin, count := range hist[:255] {
		below += float64(count)
		belowSum += float64(bin * count)
		if below == 0 || below == total {
			continue
		}
		gap := belowSum/below - (sum-belowSum)/(total-below)
		if between := below * (total - below) * gap * gap / (total * total); between > best {
			best, bestBelow, threshold = between, below, bin
		}
	}
	if variance > 0 && best/variance >= .8 {
		measureSparsity(features, gray, w, h, threshold, bestBelow/total)
	}
}

// measureSparsity takes the tone that fills three quarters of the image's
// outer sixteenth as the background and the other as the foreground; a border
// the two tones share leaves them ambiguous. dark is the share of pixels at or
// below the threshold.
func measureSparsity(features *imageFeatures, gray []float64, w, h, threshold int, dark float64) {
	band := max(1, min(w, h)/16)
	border, darkBorder := 0, 0
	for y := range h {
		for x := range w {
			if x < band || x >= w-band || y < band || y >= h-band {
				border++
				if featureGrayBin(gray[y*w+x]) <= threshold {
					darkBorder++
				}
			}
		}
	}
	foreground := dark
	switch {
	case 4*darkBorder >= 3*border:
		foreground = 1 - dark
	case 4*darkBorder > border:
		return
	}
	features.set(featureSparsity, 1-2*foreground)
}

// featureBoxBlur averages each pixel's 5×5 neighbourhood. Text lines rather
// than single strokes then set the dominant direction, and sharp edges lose
// more of their detail than soft ones.
func featureBoxBlur(out, rows, gray []float64, w, h int) {
	for y := range h {
		featureBoxPass(rows, gray, y*w, 1, w)
	}
	for x := range w {
		featureBoxPass(out, rows, x, w, h)
	}
}

// featureBoxPass averages a line of n values, step apart, over a running
// window of 5 that shrinks at the ends.
func featureBoxPass(dst, src []float64, start, step, n int) {
	var sum float64
	for k := range min(n, 3) {
		sum += src[start+k*step]
	}
	for k := range n {
		dst[start+k*step] = sum / float64(min(n-1, k+2)-max(0, k-2)+1)
		if k+3 < n {
			sum += src[start+(k+3)*step]
		}
		if k >= 2 {
			sum -= src[start+(k-2)*step]
		}
	}
}

// measureSkew takes the circular mean of the gradient directions with a
// period of 90°, weighted by squared magnitude, so horizontal and vertical
// structure agree.
func measureSkew(features *imageFeatures, gray []float64, w, h int) {
	var c, s, total float64
	for y := 1; y < h-1; y++ {
		for x := 1; x < w-1; x++ {
			i := y*w + x
			gx := gray[i-w+1] + 2*gray[i+1] + gray[i+w+1] - gray[i-w-1] - 2*gray[i-1] - gray[i+w-1]
			gy := gray[i+w-1] + 2*gray[i+w] + gray[i+w+1] - gray[i-w-1] - 2*gray[i-w] - gray[i-w+1]
			m2 := gx*gx + gy*gy
			if m2 == 0 {
				continue
			}
			cos2, sin2 := (gx*gx-gy*gy)/m2, 2*gx*gy/m2
			c, s, total = c+m2*(cos2*cos2-sin2*sin2), s+m2*2*sin2*cos2, total+m2
		}
	}
	if total == 0 || math.Hypot(c, s)/total < .3 {
		return
	}
	features.set(featureSkew, math.Abs(math.Atan2(s, c))/math.Pi)
}

func measureGrid(features *imageFeatures, grid *featureGrid, gray []float64, w, h int) {
	cells := grid.cells()
	plain := 0
	for _, cell := range cells {
		if !cell.marked {
			plain++
		}
	}
	features.set(featureBlankness, float64(plain)/float64(len(cells)))
	if lit, ok := measureLighting(cells, grid.gx, grid.gy); ok {
		features.set(featureUnevenLighting, lit)
	}
	if grid.gx >= 3 && grid.gy >= 3 {
		features.set(featureGlare, measureGlare(grid, gray, w, h))
	}
}

// measureLighting compares the brightness of background cells. Lighting
// changes gradually, so it uses the largest group of background cells joined
// by steps of at most 32.
func measureLighting(cells []featureCell, gx, gy int) (float64, bool) {
	seen := make([]bool, len(cells))
	best, bestRange := 0, 0.0
	for start := range cells {
		if size, spread := growBackgroundGroup(cells, gx, gy, start, seen); size > best {
			best, bestRange = size, spread
		}
	}
	return bestRange / 128, best >= 2 && 4*best >= len(cells)
}

// growBackgroundGroup marks the unseen background cells joined to start and
// returns their number and brightness range. Most pixels of a background cell
// sit near its median.
func growBackgroundGroup(cells []featureCell, gx, gy, start int, seen []bool) (int, float64) {
	background := func(i int) bool { return !seen[i] && 2*cells[i].near >= cells[i].count }
	if !background(start) {
		return 0, 0
	}
	seen[start] = true
	queue, lo, hi := []int{start}, cells[start].median, cells[start].median
	for k := 0; k < len(queue); k++ {
		i := queue[k]
		x, y := i%gx, i/gx
		for _, n := range [][2]int{{x - 1, y}, {x + 1, y}, {x, y - 1}, {x, y + 1}} {
			j := n[1]*gx + n[0]
			if n[0] < 0 || n[0] >= gx || n[1] < 0 || n[1] >= gy || !background(j) ||
				math.Abs(cells[j].median-cells[i].median) > 2*featureUniformRange {
				continue
			}
			seen[j] = true
			queue = append(queue, j)
			lo, hi = min(lo, cells[j].median), max(hi, cells[j].median)
		}
	}
	return len(queue), hi - lo
}

// measureGlare scores each region of clipped pixels in the reduced image by
// its area, up to a cell's, and by how much darker the unclipped pixels of the
// cells around it are. A region that reaches the image border, such as a white
// margin or the sky, is not a localized highlight, and one within a cell of
// the border counts in proportion to its distance from it.
func measureGlare(grid *featureGrid, gray []float64, w, h int) float64 {
	cellSide := min(float64(w)/float64(grid.gx), float64(h)/float64(grid.gy))
	var glare float64
	seen := make([]bool, len(gray))
	var queue []int
	for start, v := range gray {
		if seen[start] || featureGrayBin(v) < 250 {
			continue
		}
		seen[start] = true
		queue = append(queue[:0], start)
		x0, y0, x1, y1 := w, h, 0, 0
		for k := 0; k < len(queue); k++ {
			x, y := queue[k]%w, queue[k]/w
			x0, y0, x1, y1 = min(x0, x), min(y0, y), max(x1, x), max(y1, y)
			for _, n := range [][2]int{{x - 1, y}, {x + 1, y}, {x, y - 1}, {x, y + 1}} {
				j := n[1]*w + n[0]
				if n[0] >= 0 && n[0] < w && n[1] >= 0 && n[1] < h && !seen[j] && featureGrayBin(gray[j]) >= 250 {
					seen[j] = true
					queue = append(queue, j)
				}
			}
		}
		size := min(1, float64(len(queue)*len(grid.hists))/float64(len(gray))) * min(1, float64(min(x0, y0, w-1-x1, h-1-y1))/cellSide)
		if size <= glare {
			continue
		}
		var around [256]int
		n := 0
		for cy := max(0, y0*grid.gy/h-1); cy <= min(grid.gy-1, y1*grid.gy/h+1); cy++ {
			for cx := max(0, x0*grid.gx/w-1); cx <= min(grid.gx-1, x1*grid.gx/w+1); cx++ {
				for bin, count := range grid.hists[cy*grid.gx+cx][:250] {
					around[bin] += count
					n += count
				}
			}
		}
		if n > 0 {
			glare = max(glare, size*min(1, max(0, float64(255-featureHistogramRank(&around, n, .5))/128)))
		}
	}
	return glare
}

// featureTileSpan keeps a tile within a quarter of the image and on the
// 8-pixel grid when it is that large, but at least 8 pixels when the image is,
// so a small image still has whole 8×8 blocks. From 64 pixels it is at least
// 32, so each tile holds lines of both halves of the 16-pixel period that
// block artifacts compare.
func featureTileSpan(size int) int {
	span := max(min(featureTileSide, size/4), min(8, size))
	if size >= 64 {
		span = max(span, 32)
	}
	if span >= 8 {
		span &^= 7
	}
	return span
}

// featureTileStart centres tile i of n along the image, on the 8-pixel grid
// when the tile is that large.
func featureTileStart(i, n, span, size int) int {
	start := max(0, (2*i+1)*size/(2*n)-span/2)
	if span >= 8 {
		start &^= 7
	}
	return min(size-span, start)
}

// readFeatureTiles reads a 4×4 spread of full-resolution tiles, where noise
// and compression blocks are still visible. Each tile starts on the 8-pixel
// grid; an image of at most 384×384 is covered whole.
func readFeatureTiles(ctx context.Context, im image.Image, b image.Rectangle) ([]featureTile, bool) {
	w, h := featureTileSpan(b.Dx()), featureTileSpan(b.Dy())
	nx, ny := min(4, b.Dx()/w), min(4, b.Dy()/h)
	grayAt := featureGraySampler(im)
	tiles := make([]featureTile, 0, nx*ny)
	for ty := range ny {
		for tx := range nx {
			x0, y0 := featureTileStart(tx, nx, w, b.Dx()), featureTileStart(ty, ny, h, b.Dy())
			tile, ok := readFeatureTile(ctx, grayAt, b, image.Rect(x0, y0, x0+w, y0+h))
			if !ok {
				return nil, false
			}
			tiles = append(tiles, tile)
		}
	}
	return tiles, true
}

// readFeatureDetailTiles reads one full-resolution tile in each region of the
// 4×4 spread, where the reduced image of width w and height h shows the region
// most detail, so local blur is judged wherever the region has content. Each
// tile reads 3 more pixels on every side, so an edge between two tiles lies
// inside both.
func readFeatureDetailTiles(ctx context.Context, im image.Image, b image.Rectangle, gray []float64, w, h int) ([]featureTile, bool) {
	// Gradient energy of the reduced image, summed from the top left.
	stride := w + 1
	energy := make([]float64, stride*(h+1))
	for y := range h {
		for x := range w {
			var e float64
			if i := y*w + x; x > 0 && x < w-1 && y > 0 && y < h-1 {
				dx, dy := gray[i+1]-gray[i-1], gray[i+w]-gray[i-w]
				e = dx*dx + dy*dy
			}
			energy[(y+1)*stride+x+1] = e + energy[y*stride+x+1] + energy[(y+1)*stride+x] - energy[y*stride+x]
		}
	}
	spanX, spanY := featureTileSpan(b.Dx()), featureTileSpan(b.Dy())
	nx, ny := min(4, b.Dx()/spanX), min(4, b.Dy()/spanY)
	// Candidate starts step by about a pixel of the reduced image.
	stepX, stepY := max(1, b.Dx()/w), max(1, b.Dy()/h)
	grayAt := featureGraySampler(im)
	tiles := make([]featureTile, 0, nx*ny)
	for ty := range ny {
		for tx := range nx {
			rx0, rx1 := tx*b.Dx()/nx, (tx+1)*b.Dx()/nx
			ry0, ry1 := ty*b.Dy()/ny, (ty+1)*b.Dy()/ny
			bestX, bestY, best := rx0, ry0, -1.0
			for y0 := ry0; y0+spanY <= ry1; y0 += stepY {
				for x0 := rx0; x0+spanX <= rx1; x0 += stepX {
					gx0, gx1 := x0*w/b.Dx(), (x0+spanX)*w/b.Dx()
					gy0, gy1 := y0*h/b.Dy(), (y0+spanY)*h/b.Dy()
					e := energy[gy1*stride+gx1] - energy[gy0*stride+gx1] - energy[gy1*stride+gx0] + energy[gy0*stride+gx0]
					if e > best {
						bestX, bestY, best = x0, y0, e
					}
				}
			}
			r := image.Rect(bestX-3, bestY-3, bestX+spanX+3, bestY+spanY+3).Intersect(image.Rect(0, 0, b.Dx(), b.Dy()))
			tile, ok := readFeatureTile(ctx, grayAt, b, r)
			if !ok {
				return nil, false
			}
			tiles = append(tiles, tile)
		}
	}
	return tiles, true
}

// readFeatureTile reads the rectangle r of the image with bounds b, given
// relative to b.
func readFeatureTile(ctx context.Context, grayAt func(int, int) float64, b image.Rectangle, r image.Rectangle) (featureTile, bool) {
	tile := featureTile{x0: r.Min.X, y0: r.Min.Y, w: r.Dx(), h: r.Dy(), gray: make([]float64, r.Dx()*r.Dy())}
	for y := range tile.h {
		if ctx.Err() != nil {
			return featureTile{}, false
		}
		row := tile.gray[y*tile.w : (y+1)*tile.w]
		for x := range row {
			row[x] = grayAt(b.Min.X+r.Min.X+x, b.Min.Y+r.Min.Y+y)
		}
	}
	return tile, true
}

// measureTileQuality scores the full-resolution tiles: the spread for noise
// and blocks, and those placed on detail for local blur.
func measureTileQuality(features *imageFeatures, tiles, detail []featureTile) {
	measureMixedSharpness(features, detail)
	measureNoise(features, tiles)
	measureBlockArtifacts(features, tiles)
}

func measureMixedSharpness(features *imageFeatures, tiles []featureTile) {
	detailed := 0
	sharpest, softest := 0.0, 1.0
	var scratch []float64
	for _, tile := range tiles {
		scratch = slices.Grow(scratch[:0], 2*len(tile.gray))[:2*len(tile.gray)]
		if sharpness, ok := featureTileSharpness(tile, scratch); ok {
			sharpest, softest = max(sharpest, sharpness), min(softest, sharpness)
			detailed++
		}
	}
	if detailed >= 2 {
		features.set(featureMixedSharpness, sharpest-softest)
	}
}

// measureNoise takes Immerkær's estimate per smooth 8×8 block. Within those,
// the least active ones set the score.
func measureNoise(features *imageFeatures, tiles []featureTile) {
	sigmas := make([]float64, 0, len(tiles)*(featureTileSide/8)*(featureTileSide/8))
	for _, tile := range tiles {
		for by := 0; by+8 <= tile.h; by += 8 {
			for bx := 0; bx+8 <= tile.w; bx += 8 {
				if sigma, ok := featureBlockNoise(tile, bx, by); ok {
					sigmas = append(sigmas, sigma)
				}
			}
		}
	}
	if len(sigmas) >= 8 {
		slices.Sort(sigmas)
		features.set(featureNoise, sigmas[(len(sigmas)-1)/10]/16)
	}
}

func measureBlockArtifacts(features *imageFeatures, tiles []featureTile) {
	var blocks featureBlockLines
	for _, tile := range tiles {
		blocks.add(tile)
	}

	// The strongest of the 8 offsets is the block grid, so a cropped JPEG still
	// scores, and the next strongest shows how often content alone stands out
	// at an offset: an edge falls on a few lines of one, and grids of 4 or 2
	// pixels stand out at two or four alike. JPEG blocks repeat along both
	// axes; content aligned to 8 pixels rarely does, so the weaker direction
	// counts, and both must be measured.
	score := 1.0
	for d := range blocks.lines {
		if !blocks.measured[d] {
			return
		}
		// Blocks on under half of the image count in proportion to it, so
		// the edge of one shape is not a grid. A JPEG steps on every line of
		// its grid, so alternate lines of an offset jump about as often, while
		// a pattern of 16 pixels steps on every other one: their mean counts,
		// up to twice the weaker.
		var shares [8]float64
		for offset := range shares {
			var half [2]float64
			for p := range half {
				o := offset + 8*p
				if n := max(blocks.lines[d][o], (blocks.all[d][o]+1)/2); n > 0 {
					half[p] = float64(blocks.jumps[d][o]) / float64(n)
				}
			}
			shares[offset] = min((half[0]+half[1])/2, 2*min(half[0], half[1]))
		}
		slices.Sort(shares[:])
		score = min(score, shares[7]-shares[6])
	}
	features.set(featureBlockArtifacts, score)
}

// featureTileSharpness re-blurs the tile: blurring removes most of a sharp
// edge's Laplacian energy and little of a soft one's, whatever the contrast.
// A tile without enough gradient has no edges to judge. scratch holds two
// tiles.
func featureTileSharpness(tile featureTile, scratch []float64) (float64, bool) {
	g, w := tile.gray, tile.w
	blurred := scratch[:len(g)]
	featureBoxBlur(blurred, scratch[len(g):2*len(g)], g, w, tile.h)
	var detail, left, gradient float64
	n := 0
	for y := 1; y < tile.h-1; y++ {
		for x := 1; x < w-1; x++ {
			i := y*w + x
			lap := g[i-1] + g[i+1] + g[i-w] + g[i+w] - 4*g[i]
			soft := blurred[i-1] + blurred[i+1] + blurred[i-w] + blurred[i+w] - 4*blurred[i]
			dx, dy := (g[i+1]-g[i-1])/2, (g[i+w]-g[i-w])/2
			detail += lap * lap
			left += soft * soft
			gradient += dx*dx + dy*dy
			n++
		}
	}
	if detail == 0 || gradient < 16*float64(n) {
		return 0, false
	}
	return max(0, 1-math.Sqrt(left/detail)), true
}

// featureBlockNoise takes Immerkær's estimate for an 8×8 block and says
// whether the block is smooth. Blocks more than a quarter clipped are skipped,
// since clipping hides noise.
func featureBlockNoise(tile featureTile, bx, by int) (float64, bool) {
	w, clipped := tile.w, 0
	for y := by; y < by+8; y++ {
		for _, v := range tile.gray[y*w+bx : y*w+bx+8] {
			if v < .5 || v > 254.5 {
				clipped++
			}
		}
	}
	if clipped > 16 {
		return 0, false
	}
	var mask, wideMask, xx, yy, xy, mx, my float64
	g := tile.gray
	for y := by + 1; y < by+7; y++ {
		for x := bx + 1; x < bx+7; x++ {
			i := y*w + x
			mask += math.Abs(4*g[i] - 2*(g[i-1]+g[i+1]+g[i-w]+g[i+w]) + g[i-w-1] + g[i-w+1] + g[i+w-1] + g[i+w+1])
			dx, dy := (g[i+1]-g[i-1])/2, (g[i+w]-g[i-w])/2
			xx, yy, xy, mx, my = xx+dx*dx, yy+dy*dy, xy+dx*dy, mx+dx, my+dy
			// The same mask with its taps two pixels apart reaches the
			// block's edge from the 4×4 centres.
			if x >= bx+2 && x < bx+6 && y >= by+2 && y < by+6 {
				wideMask += math.Abs(4*g[i] - 2*(g[i-2]+g[i+2]+g[i-2*w]+g[i+2*w]) + g[i-2*w-2] + g[i-2*w+2] + g[i+2*w-2] + g[i+2*w+2])
			}
		}
	}
	sigma := math.Sqrt(math.Pi/2) / (6 * 36) * mask
	wide := math.Sqrt(math.Pi/2) / (6 * 16) * wideMask

	// The gradients' covariance, without the mean gradient that a plane adds.
	// Noise of level sigma spreads it evenly at about sigma²/2; edges, strokes
	// and hatching stretch it along one direction or beyond what the noise
	// explains. Gradients too weak to matter leave the block smooth.
	xx, yy, xy = xx/36-mx*mx/1296, yy/36-my*my/1296, xy/36-mx*my/1296
	mid, spread := (xx+yy)/2, math.Hypot((xx-yy)/2, xy)
	strongest, weakest := mid+spread, mid-spread
	// Grain is white, so the two tap spacings agree on it. A pattern that
	// repeats every pixel or two, such as a checkerboard or a dot screen,
	// responds to them very differently.
	return sigma, (strongest <= 16 || 4*weakest >= strongest && strongest <= 2*sigma*sigma) &&
		wide <= 2*sigma+1 && sigma <= 2*wide+1
}

// featureBlockLines counts, at each offset on a 16-pixel period of the image,
// two of the 8-pixel grid, the lines between neighbouring columns, then rows,
// of the tiles, and those where the gray level jumps. A JPEG block edge changes the step from one column to
// the next by its own error, which can raise or lower the step, so a line
// jumps where that change stands out from the lines on either side and from
// the block centres 4 lines away: smooth content leaves a weaker kink at the
// centres, while a pattern repeating every 4 pixels or fewer changes as much
// there. It must exceed the strongest of them by a quarter, so texture, which
// changes the step at every line, hides the faint blocks of a good JPEG as it
// does from the eye. A tile where no line changes it by a quarter of a gray
// level on average, as in a plain margin, adds no lines. The lines counted are
// far enough from the tile's ends to have the 4 around them, as many at each
// offset of the 8-pixel grid where the tile is long enough. A tile under 16
// pixels along a direction has too few.
type featureBlockLines struct {
	all, lines, jumps [2][16]int
	measured          [2]bool
	change            []float64
}

func (b *featureBlockLines) add(tile featureTile) {
	g, w, h := tile.gray, tile.w, tile.h
	b.change = slices.Grow(b.change[:0], w+h)[:w+h]
	clear(b.change)
	change := [2][]float64{b.change[:w], b.change[w:]}
	// The step into a line is the difference from the pixel before it.
	for y := range h {
		for x := range w {
			i := y*w + x
			if x >= 2 && x+1 < w {
				change[0][x] += math.Abs(2*g[i]-3*g[i-1]+g[i-2]-(g[i+1]-g[i])) / 2 / float64(h)
			}
			if y >= 2 && y+1 < h {
				change[1][y] += math.Abs(2*g[i]-3*g[i-w]+g[i-2*w]-(g[i+w]-g[i])) / 2 / float64(w)
			}
		}
	}
	origin := [2]int{tile.x0, tile.y0}
	for d, c := range change {
		n := len(c) - 11
		if n >= 8 {
			n &^= 7
		}
		if len(c) < 16 {
			continue
		}
		b.measured[d] = true
		quiet := slices.Max(c) <= .25
		for k := 6; k < 6+n; k++ {
			offset := (origin[d] + k) % 16
			b.all[d][offset]++
			if quiet {
				continue
			}
			b.lines[d][offset]++
			if c[k] > 1.25*max(c[k-1], c[k+1], c[k-4], c[k+4]) {
				b.jumps[d][offset]++
			}
		}
	}
}
