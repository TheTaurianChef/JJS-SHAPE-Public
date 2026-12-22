#include <stdio.h>
#include <stdlib.h>
#include <math.h>
/* For each Q: walk F_Q by the next-term rule, count terms, check bc-ad==1, and sum |F_v - v/N| and its square.
   N is needed first: N = 1 + sum_{q<=Q} phi(q). */
int main(int argc, char **argv) {
    int Qmax = atoi(argv[1]);
    int *phi = malloc((Qmax + 1)*sizeof(int));
    for (int i = 0; i <= Qmax; i++) phi[i] = i;
    for (int p = 2; p <= Qmax; p++) if (phi[p] == p) for (int k = p; k <= Qmax; k += p) phi[k] -= phi[k]/p;
    for (int ai = 2; ai < argc; ai++) {
        long Q = atol(argv[ai]); long N = 1; for (long q = 1; q <= Q; q++) N += phi[q];
        long a = 0, b = 1, c = 1, d = Q, v = 0, bad = 0; double S1 = 0, S2 = 0;
        /* v indexes terms 0..N-1 ; F_0 = 0/1 compared with 0/(N-1) convention: use v/(N-1) so both ends match */
        double e = 0; S1 += 0; v = 1;
        while (c <= Q) {
            if (b*c - a*d != 1) bad++;
            long k = (Q + b)/d, e2 = k*c - a, f2 = k*d - b;
            a = c; b = d; c = e2; d = f2;
            e = (double)a/b - (double)v/(N - 1); S1 += fabs(e); S2 += e*e; v++;
            if (a == 1 && b == 1) break;
        }
        printf("%ld %ld %ld %ld %.10e %.10e\n", Q, N, v, bad, S1, S2);
        fflush(stdout);
    }
    return 0;
}
