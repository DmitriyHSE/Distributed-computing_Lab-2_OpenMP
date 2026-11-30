#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <limits.h>
#include <omp.h>

typedef struct {
    double x, y;
} Point;

typedef struct {
    Point *pts;
    int n;
} Hull;


static inline int sign_cross(const Point *a, const Point *b, const Point *c) {
    const long double abx = (long double)b->x - (long double)a->x;
    const long double aby = (long double)b->y - (long double)a->y;
    const long double acx = (long double)c->x - (long double)a->x;
    const long double acy = (long double)c->y - (long double)a->y;
    const long double v = abx * acy - aby * acx;
    const long double s1 = fabsl(abx) + fabsl(aby);
    const long double s2 = fabsl(acx) + fabsl(acy);
    const long double eps = 32.0L * LDBL_EPSILON * s1 * s2;
    if (v > eps) return  1;
    if (v < -eps) return -1;
    return 0;
}

static int cmp_point(const void *va, const void *vb) {
    const Point *a = (const Point *)va;
    const Point *b = (const Point *)vb;
    if (a->x < b->x) return -1;
    if (a->x > b->x) return  1;
    if (a->y < b->y) return -1;
    if (a->y > b->y) return  1;
    return 0;
}

static int all_collinear(const Point *p, int n) {
    if (n <= 2) return 1;
    for (int i = 2; i < n; ++i) {
        if (sign_cross(&p[0], &p[1], &p[i]) != 0)
            return 0;
    }
    return 1;
}

static int andrew_hull(const Point *pts, int n, Point *out) {
    if (n <= 0) return 0;
    if (n == 1) {
        out[0] = pts[0];
        return 1;
    }
    if (n == 2) {
        out[0] = pts[0];
        out[1] = pts[1];
        return 2;
    }
    int k = 0;
    for (int i = 0; i < n; ++i) {
        while (k >= 2 && sign_cross(&out[k - 2], &out[k - 1], &pts[i]) <= 0)
            --k;
        out[k++] = pts[i];
    }
    const int lower_k = k;
    for (int i = n - 2; i >= 0; --i) {
        while (k > lower_k &&
               sign_cross(&out[k - 2], &out[k - 1], &pts[i]) <= 0)
            --k;
        out[k++] = pts[i];
    }
    return k - 1;
}

static int cleanup_hull(Point *out, int k) {
    if (k <= 2) return k;
    int m = k;
    int changed = 1;
    while (changed && m > 2) {
        changed = 0;
        for (int i = 0; i < m; ++i) {
            const int prev = (i - 1 + m) % m;
            const int next = (i + 1) % m;
            if (sign_cross(&out[prev], &out[i], &out[next]) == 0) {
                for (int j = i; j + 1 < m; ++j)
                    out[j] = out[j + 1];
                --m;
                changed = 1;
                break;
            }
        }
    }
    return m;
}

static int merge_by_andrew(const Point *L, int ln, const Point *R, int rn, Point *out) {
    const int n = ln + rn;
    if (n <= 0) return 0;
    Point *points = (Point *)malloc((size_t)n * sizeof(Point));
    Point *scratch = (Point *)malloc((size_t)2 * (size_t)n * sizeof(Point));
    if (!points || !scratch) {
        free(points);
        free(scratch);
        return -1;
    }
    memcpy(points, L, (size_t)ln * sizeof(Point));
    memcpy(points + ln, R, (size_t)rn * sizeof(Point));
    qsort(points, (size_t)n, sizeof(Point), cmp_point);
    int unique_n = 0;
    for (int i = 0; i < n; ++i) {
        if (unique_n == 0 || cmp_point(&points[i], &points[unique_n - 1]) != 0)
            points[unique_n++] = points[i];
    }
    const int hn = andrew_hull(points, unique_n, scratch);
    memcpy(out, scratch, (size_t)hn * sizeof(Point));
    free(points);
    free(scratch);
    return hn;
}

static int upper_tangent(const Point *L, int ln, const Point *R, int rn, int *li, int *ri) {
    int l = 0;
    for (int i = 1; i < ln; ++i) {
        if (L[i].x > L[l].x ||
            (L[i].x == L[l].x && L[i].y > L[l].y))
            l = i;
    }
    int r = 0;
    for (int i = 1; i < rn; ++i) {
        if (R[i].x < R[r].x ||
            (R[i].x == R[r].x && R[i].y > R[r].y))
            r = i;
    }
    const int limit = 4 * (ln + rn) + 8;
    for (int step = 0; step < limit; ++step) {
        int moved = 0;
        const int lnext = (l + 1) % ln;
        if (sign_cross(&L[l], &R[r], &L[lnext]) > 0) {
            l = lnext;
            moved = 1;
        }
        const int rprev = (r - 1 + rn) % rn;
        if (sign_cross(&L[l], &R[r], &R[rprev]) > 0) {
            r = rprev;
            moved = 1;
        }
        if (!moved) {
            *li = l;
            *ri = r;
            return 1;
        }
    }
    return 0;
}

static int lower_tangent(const Point *L, int ln, const Point *R, int rn, int *li, int *ri) {
    int l = 0;
    for (int i = 1; i < ln; ++i) {
        if (L[i].x > L[l].x ||
            (L[i].x == L[l].x && L[i].y < L[l].y))
            l = i;
    }
    int r = 0;
    for (int i = 1; i < rn; ++i) {
        if (R[i].x < R[r].x ||
            (R[i].x == R[r].x && R[i].y < R[r].y))
            r = i;
    }
    const int limit = 4 * (ln + rn) + 8;
    for (int step = 0; step < limit; ++step) {
        int moved = 0;
        const int lprev = (l - 1 + ln) % ln;
        if (sign_cross(&L[l], &R[r], &L[lprev]) < 0) {
            l = lprev;
            moved = 1;
        }
        const int rnext = (r + 1) % rn;
        if (sign_cross(&L[l], &R[r], &R[rnext]) < 0) {
            r = rnext;
            moved = 1;
        }
        if (!moved) {
            *li = l;
            *ri = r;
            return 1;
        }
    }
    return 0;
}

static int merge_hulls(const Point *L, int ln, const Point *R, int rn, Point *out)
{
    if (ln <= 0 || rn <= 0) return -1;
    if (ln < 3 || rn < 3)
        return merge_by_andrew(L, ln, R, rn, out);
    int l_top, r_top, l_bottom, r_bottom;
    if (!upper_tangent(L, ln, R, rn, &l_top, &r_top) ||
        !lower_tangent(L, ln, R, rn, &l_bottom, &r_bottom))
        return merge_by_andrew(L, ln, R, rn, out);
    int k = 0;
    int i = r_bottom;
    for (;;) {
        out[k++] = R[i];
        if (i == r_top) break;
        i = (i + 1) % rn;
        if (k > ln + rn) return -1;
    }
    i = l_top;
    for (;;) {
        out[k++] = L[i];
        if (i == l_bottom) break;
        i = (i + 1) % ln;
        if (k > ln + rn) return -1;
    }
    return cleanup_hull(out, k);
}

static int verify_hull(const Point *h, int n) {
    if (n <= 2) return 1;
    for (int i = 0; i < n; ++i) {
        const int j = (i + 1) % n;
        const int k = (i + 2) % n;
        if (sign_cross(&h[i], &h[j], &h[k]) < 0)
            return 0;
    }
    return 1;
}

#define BASE_CASE_SIZE 2048

static void build_hull_rec(Point *pts, int n, Hull *out, int depth, int max_parallel_depth) {
    out->pts = NULL;
    out->n = -1;
    if (n <= 0) {
        out->n = 0;
        return;
    }
    if (n == 1) {
        out->pts = (Point *)malloc(sizeof(Point));
        if (!out->pts) return;
        out->pts[0] = pts[0];
        out->n = 1;
        return;
    }
    if (n == 2) {
        out->pts = (Point *)malloc(2 * sizeof(Point));
        if (!out->pts) return;
        out->pts[0] = pts[0];
        out->pts[1] = pts[1];
        out->n = 2;
        return;
    }
    if (all_collinear(pts, n)) {
        out->pts = (Point *)malloc(2 * sizeof(Point));
        if (!out->pts) return;
        out->pts[0] = pts[0];
        out->pts[1] = pts[n - 1];
        out->n = 2;
        return;
    }
    if (n <= BASE_CASE_SIZE) {
        out->pts = (Point *)malloc((size_t)2 * (size_t)n * sizeof(Point));
        if (!out->pts) return;
        out->n = andrew_hull(pts, n, out->pts);
        Point *smaller = (Point *)realloc(out->pts,(size_t)out->n * sizeof(Point));
        if (smaller) out->pts = smaller;
        return;
    }
    const int mid = n / 2;
    Hull L = { NULL, -1 };
    Hull R = { NULL, -1 };
    if (depth < max_parallel_depth) {
        #pragma omp task shared(L) firstprivate(pts, mid, depth, max_parallel_depth)
        build_hull_rec(pts, mid, &L, depth + 1, max_parallel_depth);
        #pragma omp task shared(R) firstprivate(pts, mid, n, depth, max_parallel_depth)
        build_hull_rec(pts + mid, n - mid, &R, depth + 1, max_parallel_depth);
        #pragma omp taskwait
    } 
    else {
        build_hull_rec(pts, mid, &L, depth + 1, max_parallel_depth);
        build_hull_rec(pts + mid, n - mid, &R, depth + 1, max_parallel_depth);
    }
    if (L.n < 0 || R.n < 0) {
        free(L.pts);
        free(R.pts);
        return;
    }
    const size_t capacity = (size_t)L.n + (size_t)R.n;
    Point *merged = (Point *)malloc(capacity * sizeof(Point));
    if (!merged) {
        free(L.pts);
        free(R.pts);
        return;
    }
    const int merged_n = merge_hulls(L.pts, L.n, R.pts, R.n, merged);
    free(L.pts);
    free(R.pts);
    if (merged_n < 0) {
        free(merged);
        return;
    }
    Point *smaller = (Point *)realloc(merged,(size_t)merged_n * sizeof(Point));
    out->pts = smaller ? smaller : merged;
    out->n = merged_n;
}

static void write_svg(const char *fname,
                      const Point *all, int n_all,
                      const Point *hull, int hn,
                      int max_points_draw)
{
    if (n_all <= 0) return;
    double xmin = all[0].x, xmax = all[0].x;
    double ymin = all[0].y, ymax = all[0].y;
    for (int i = 1; i < n_all; ++i) {
        if (all[i].x < xmin) xmin = all[i].x;
        if (all[i].x > xmax) xmax = all[i].x;
        if (all[i].y < ymin) ymin = all[i].y;
        if (all[i].y > ymax) ymax = all[i].y;
    }
    const double width = 800.0;
    const double height = 800.0;
    const double margin = 25.0;
    double dx = xmax - xmin;
    double dy = ymax - ymin;
    if (dx <= 0.0) dx = 1.0;
    if (dy <= 0.0) dy = 1.0;
    const double sx = (width - 2.0 * margin) / dx;
    const double sy = (height - 2.0 * margin) / dy;
    const double scale = sx < sy ? sx : sy;
    const double ox = margin + (width - 2.0 * margin - dx * scale) / 2.0;
    const double oy = margin + (height - 2.0 * margin - dy * scale) / 2.0;
    FILE *f = fopen(fname, "w");
    if (!f) {
        fprintf(stderr, "Cannot open SVG file %s\n", fname);
        return;
    }
    fprintf(f, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    fprintf(f, "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"%.0f\" height=\"%.0f\">\n", width, height);
    fprintf(f, "<rect width=\"100%%\" height=\"100%%\" fill=\"white\"/>\n");
    int step = 1;
    if (max_points_draw > 0 && n_all > max_points_draw)
        step = (n_all + max_points_draw - 1) / max_points_draw;
    for (int i = 0; i < n_all; i += step) {
        const double px = ox + (all[i].x - xmin) * scale;
        const double py = oy + (ymax - all[i].y) * scale;
        fprintf(f, "<circle cx=\"%.2f\" cy=\"%.2f\" r=\"1.5\" fill=\"#3070c0\" opacity=\"0.55\"/>\n", px, py);
    }
    if (hn >= 3) {
        fprintf(f, "<polygon points=\"");
        for (int i = 0; i < hn; ++i) {
            const double px = ox + (hull[i].x - xmin) * scale;
            const double py = oy + (ymax - hull[i].y) * scale;
            fprintf(f, "%.2f,%.2f ", px, py);
        }
        fprintf(f, "\" fill=\"rgba(255,0,0,0.08)\" stroke=\"red\" stroke-width=\"2\"/>\n");
    } 
    else if (hn == 2) {
        const double x1 = ox + (hull[0].x - xmin) * scale;
        const double y1 = oy + (ymax - hull[0].y) * scale;
        const double x2 = ox + (hull[1].x - xmin) * scale;
        const double y2 = oy + (ymax - hull[1].y) * scale;
        fprintf(f, "<line x1=\"%.2f\" y1=\"%.2f\" x2=\"%.2f\" y2=\"%.2f\" stroke=\"red\" stroke-width=\"2\"/>\n", x1, y1, x2, y2);
    }
    for (int i = 0; i < hn; ++i) {
        const double px = ox + (hull[i].x - xmin) * scale;
        const double py = oy + (ymax - hull[i].y) * scale;
        fprintf(f, "<circle cx=\"%.2f\" cy=\"%.2f\" r=\"4\" fill=\"red\"/>\n",
                px, py);
    }
    fprintf(f, "</svg>\n");
    fclose(f);
    fprintf(stderr, "SVG: %s\n", fname);
}

static int compute_parallel_depth(int threads) {
    if (threads <= 1) return 0;
    long long target_tasks = (long long)threads * 4;
    long long tasks = 1;
    int depth = 0;
    while (tasks < target_tasks && depth < 20) {
        tasks *= 2;
        ++depth;
    }
    return depth;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s input.txt output.txt [threads]\n", argv[0]);
        return 1;
    }
    const char *input_name = argv[1];
    const char *output_name = argv[2];
    int threads = (argc >= 4) ? atoi(argv[3]) : omp_get_max_threads();
    if (threads <= 0) threads = omp_get_max_threads();
    if (threads <= 0) threads = 1;
    FILE *fin = fopen(input_name, "r");
    if (!fin) {
        fprintf(stderr, "Cannot open input file %s\n", input_name);
        return 1;
    }
    long long input_n_ll;
    if (fscanf(fin, "%lld", &input_n_ll) != 1 ||
        input_n_ll <= 0 || input_n_ll > 100000000LL ||
        input_n_ll > INT_MAX) {
        fprintf(stderr, "Invalid N (expected 1..100000000)\n");
        fclose(fin);
        return 1;
    }
    const int input_n = (int)input_n_ll;
    Point *pts = (Point *)malloc((size_t)input_n * sizeof(Point));
    if (!pts) {
        fprintf(stderr, "Out of memory for input points\n");
        fclose(fin);
        return 1;
    }
    for (int i = 0; i < input_n; ++i) {
        if (fscanf(fin, "%lf %lf", &pts[i].x, &pts[i].y) != 2 ||
            !isfinite(pts[i].x) || !isfinite(pts[i].y)) {
            fprintf(stderr, "Invalid point at line %d\n", i + 2);
            free(pts);
            fclose(fin);
            return 1;
        }
    }
    fclose(fin);
    double t0 = omp_get_wtime();
    qsort(pts, (size_t)input_n, sizeof(Point), cmp_point);
    int n = 0;
    for (int i = 0; i < input_n; ++i) {
        if (n == 0 || cmp_point(&pts[i], &pts[n - 1]) != 0)
            pts[n++] = pts[i];
    }
    const double t_sort = omp_get_wtime() - t0;
    Hull result = { NULL, -1 };
    const int max_parallel_depth = compute_parallel_depth(threads);
    t0 = omp_get_wtime();
    #pragma omp parallel num_threads(threads)
    {
        #pragma omp single
        build_hull_rec(pts, n, &result, 0, max_parallel_depth);
    }
    const double t_hull = omp_get_wtime() - t0;
    if (result.n < 0 || !result.pts) {
        fprintf(stderr, "Failed to construct convex hull (out of memory or merge error)\n");
        free(pts);
        free(result.pts);
        return 1;
    }
    const int ok = verify_hull(result.pts, result.n);
    FILE *fout = fopen(output_name, "w");
    if (!fout) {
        fprintf(stderr, "Cannot open output file %s\n", output_name);
        free(pts);
        free(result.pts);
        return 1;
    }
    fprintf(fout, "%d\n", result.n);
    for (int i = 0; i < result.n; ++i)
        fprintf(fout, "%.17g %.17g\n", result.pts[i].x, result.pts[i].y);
    fclose(fout);
    fprintf(stderr,
            "N=%d threads=%d hull=%d sort=%.6fs build=%.6fs total=%.6fs%s\n",
            n, threads, result.n, t_sort, t_hull, t_sort + t_hull,
            ok ? "" : "  [WARN: non-convex hull or wrong orientation]");
    char svg_name[512];
    snprintf(svg_name, sizeof(svg_name), "%s.svg", output_name);
    write_svg(svg_name, pts, n, result.pts, result.n, 50000);
    free(pts);
    free(result.pts);
    return ok ? 0 : 2;
}