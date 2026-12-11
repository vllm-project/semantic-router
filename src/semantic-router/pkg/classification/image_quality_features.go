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

// featureCell summarizes one cell of the grid over the reduced image.
type featureCell struct {
	lo, hi, median    float64
	count, near, clip int
}

func (c *featureCell) uniform() bool { return c.hi-c.lo <= featureUniformRange }

// featureTile is a full-resolution region at x0, y0 in the image.
type featureTile struct {
	x0, y0, w, h int
	gray         []float64
}

// measureLowContrast reads the range between the 0.1st and 99.9th
// percentiles of the full-resolution histogram. scikit-image's
// is_low_contrast uses the 1st and 99th; narrower tails keep a sparse page's
// text in the range.
func measureLowContrast(features *imageFeatures, hist *[256]int) {
	samples := 0
	for _, count := range hist {
		samples += count
	}
	features.set(featureLowContrast, 1-float64(featureHistogramRank(hist, samples, .999)-featureHistogramRank(hist, samples, .001))/255)
}

// measureGrayQuality scores the reduced grayscale image.
func measureGrayQuality(features *imageFeatures, gray []float64, w, h int) {
	blurred := make([]float64, len(gray))
	featureBoxBlur(blurred, make([]float64, len(gray)), gray, w, h)
	measureSkew(features, blurred, w, h)
	var hist [256]int
	for _, v := range gray {
		hist[featureGrayBin(v)]++
	}
	measureHistogram(features, &hist, len(gray))
	measureGrid(features, gray, w, h)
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

func measureHistogram(features *imageFeatures, hist *[256]int, n int) {
	total := float64(n)
	var entropy, sum float64
	for bin, count := range hist {
		if count > 0 {
			p := float64(count) / total
			entropy -= p * math.Log2(p)
			sum += float64(bin * count)
		}
	}
	features.set(featureGrayscaleEntropy, entropy/8)

	// Otsu's threshold; its separability says whether there is a foreground.
	mean := sum / total
	var variance float64
	for bin, count := range hist {
		variance += float64(count) * (float64(bin) - mean) * (float64(bin) - mean)
	}
	variance /= total
	var below, belowSum, best, bestBelow float64
	for bin, count := range hist[:255] {
		below += float64(count)
		belowSum += float64(bin * count)
		if below == 0 || below == total {
			continue
		}
		gap := belowSum/below - (sum-belowSum)/(total-below)
		if between := below * (total - below) * gap * gap / (total * total); between > best {
			best, bestBelow = between, below
		}
	}
	if variance > 0 && best/variance >= .8 {
		features.set(featureSparsity, 1-2*min(bestBelow, total-bestBelow)/total)
	}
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

func measureGrid(features *imageFeatures, gray []float64, w, h int) {
	gx, gy := max(1, min(8, w/4)), max(1, min(8, h/4))
	cells := make([]featureCell, gx*gy)
	uniform := 0
	for cy := range gy {
		for cx := range gx {
			cell := summarizeFeatureCell(gray, w, image.Rect(cx*w/gx, cy*h/gy, (cx+1)*w/gx, (cy+1)*h/gy))
			if cell.uniform() {
				uniform++
			}
			cells[cy*gx+cx] = cell
		}
	}
	features.set(featureBlankness, float64(uniform)/float64(len(cells)))
	if lit, ok := measureLighting(cells, gx, gy); ok {
		features.set(featureUnevenLighting, lit)
	}
	if gx >= 3 && gy >= 3 {
		features.set(featureGlare, measureGlare(cells, gx, gy))
	}
}

func summarizeFeatureCell(gray []float64, w int, r image.Rectangle) featureCell {
	cell := featureCell{lo: 256, hi: -1, count: r.Dx() * r.Dy()}
	var hist [256]int
	for y := r.Min.Y; y < r.Max.Y; y++ {
		for _, v := range gray[y*w+r.Min.X : y*w+r.Max.X] {
			cell.lo, cell.hi = min(cell.lo, v), max(cell.hi, v)
			hist[featureGrayBin(v)]++
		}
	}
	median := featureHistogramRank(&hist, cell.count, .5)
	cell.median = float64(median)
	for bin := max(0, median-featureUniformRange); bin <= min(255, median+featureUniformRange); bin++ {
		cell.near += hist[bin]
	}
	for _, count := range hist[250:] {
		cell.clip += count
	}
	return cell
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

// measureGlare scores clipped highlights by how much darker their
// surroundings are. The median neighbour ignores a dark band along one side,
// so the edge of a bright region does not read as glare.
func measureGlare(cells []featureCell, gx, gy int) float64 {
	var glare float64
	around := make([]float64, 0, 8)
	for i, cell := range cells {
		darker := min(1, max(0, (255-featureNeighbourMedian(cells, gx, gy, i, around))/128))
		glare = max(glare, float64(cell.clip)/float64(cell.count)*darker)
	}
	return glare
}

// featureNeighbourMedian returns the median brightness of the cells around
// cell i, using around as scratch for 8 values.
func featureNeighbourMedian(cells []featureCell, gx, gy, i int, around []float64) float64 {
	cx, cy := i%gx, i/gx
	around = around[:0]
	for ny := max(0, cy-1); ny <= min(gy-1, cy+1); ny++ {
		for nx := max(0, cx-1); nx <= min(gx-1, cx+1); nx++ {
			if nx != cx || ny != cy {
				around = append(around, cells[ny*gx+nx].median)
			}
		}
	}
	slices.Sort(around)
	n := len(around)
	return (around[(n-1)/2] + around[n/2]) / 2
}

// featureTileSpan keeps a tile within a quarter of the image and on the
// 8-pixel grid when it is that large.
func featureTileSpan(size int) int {
	span := min(featureTileSide, size/4)
	if span >= 8 {
		span &^= 7
	}
	return max(1, span)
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

// readFeatureTiles reads a 4×4 spread of full-resolution tiles, where noise,
// compression blocks and local blur are still visible. Each tile starts on the
// 8-pixel grid; an image of at most 384×384 is covered whole.
func readFeatureTiles(ctx context.Context, im image.Image, b image.Rectangle) ([]featureTile, bool) {
	w, h := featureTileSpan(b.Dx()), featureTileSpan(b.Dy())
	nx, ny := min(4, b.Dx()/w), min(4, b.Dy()/h)
	grayAt := featureGraySampler(im)
	tiles := make([]featureTile, 0, nx*ny)
	for ty := range ny {
		for tx := range nx {
			x0, y0 := featureTileStart(tx, nx, w, b.Dx()), featureTileStart(ty, ny, h, b.Dy())
			tile := featureTile{x0: x0, y0: y0, w: w, h: h, gray: make([]float64, w*h)}
			for y := range h {
				if ctx.Err() != nil {
					return nil, false
				}
				row := tile.gray[y*w : (y+1)*w]
				for x := range row {
					row[x] = grayAt(b.Min.X+x0+x, b.Min.Y+y0+y)
				}
			}
			tiles = append(tiles, tile)
		}
	}
	return tiles, true
}

// measureTileQuality scores the full-resolution tiles.
func measureTileQuality(features *imageFeatures, tiles []featureTile) {
	measureMixedSharpness(features, tiles)
	measureNoise(features, tiles)
	measureBlockArtifacts(features, tiles)
}

func measureMixedSharpness(features *imageFeatures, tiles []featureTile) {
	detailed := 0
	sharpest, softest := 0.0, 1.0
	scratch := make([]float64, 2*len(tiles[0].gray))
	for _, tile := range tiles {
		if sharpness, ok := featureTileSharpness(tile, scratch); ok {
			sharpest, softest = max(sharpest, sharpness), min(softest, sharpness)
			detailed++
		}
	}
	if detailed >= 2 {
		features.set(featureMixedSharpness, sharpest-softest)
	}
}

// measureNoise takes Immerkær's estimate per 8×8 block; the least active
// blocks are the smooth ones.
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
	var steps [2][8]float64
	var counts [2][8]int
	for _, tile := range tiles {
		addFeatureBlockSteps(tile, &steps, &counts)
	}

	// The strongest of the 8 offsets is the block grid, so a cropped JPEG still
	// scores. JPEG blocks repeat along both axes; content aligned to 8 pixels
	// rarely does, so the weaker direction counts.
	ratio, measured := math.Inf(1), false
	for d := range steps {
		if r, ok := featureBlockRatio(&steps[d], &counts[d]); ok {
			ratio, measured = min(ratio, r), true
		}
	}
	if measured {
		features.set(featureBlockArtifacts, (ratio-1)/3)
	}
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

// featureBlockNoise skips blocks that are more than a quarter clipped, since
// clipping hides noise.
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
	var sum float64
	g := tile.gray
	for y := by + 1; y < by+7; y++ {
		for x := bx + 1; x < bx+7; x++ {
			i := y*w + x
			sum += math.Abs(4*g[i] - 2*(g[i-1]+g[i+1]+g[i-w]+g[i+w]) + g[i-w-1] + g[i-w+1] + g[i+w-1] + g[i+w+1])
		}
	}
	return math.Sqrt(math.Pi/2) / (6 * 36) * sum, true
}

// addFeatureBlockSteps adds each step between neighbours to its direction and
// to its offset on the image's 8-pixel grid.
func addFeatureBlockSteps(tile featureTile, steps *[2][8]float64, counts *[2][8]int) {
	g, w := tile.gray, tile.w
	for y := range tile.h {
		for x := range w {
			i := y*w + x
			if x > 0 && w >= 16 {
				steps[0][(tile.x0+x)%8] += math.Abs(g[i] - g[i-1])
				counts[0][(tile.x0+x)%8]++
			}
			if y > 0 && tile.h >= 16 {
				steps[1][(tile.y0+y)%8] += math.Abs(g[i] - g[i-w])
				counts[1][(tile.y0+y)%8]++
			}
		}
	}
}

// featureBlockRatio compares the mean step at the strongest offset with the
// mean step at the other seven.
func featureBlockRatio(steps *[8]float64, counts *[8]int) (float64, bool) {
	var means [8]float64
	strongest := 0
	for offset := range means {
		if counts[offset] == 0 {
			return 0, false
		}
		means[offset] = steps[offset] / float64(counts[offset])
		if means[offset] > means[strongest] {
			strongest = offset
		}
	}
	var others float64
	for offset, mean := range means {
		if offset != strongest {
			others += mean / 7
		}
	}
	switch {
	case others > 0:
		return means[strongest] / others, true
	case means[strongest] > 0:
		return math.Inf(1), true
	default:
		return 1, true
	}
}
