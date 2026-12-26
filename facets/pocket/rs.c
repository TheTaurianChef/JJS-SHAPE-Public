/* Riemann-Siegel Z(t) in long double, remainder terms C0, C1, C2. Finds a block of consecutive zeros.
   usage: rs T0 nzeros out.txt [K] -> from the first good Gram point >= T0 to a good Gram point after nzeros zeros.
   Output: zero, unfolded offset x=(theta(z)-theta(g_start))/pi, Gram index n of the interval [g_n, g_{n+1}). */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
typedef long double LD;
static const LD PI = 3.141592653589793238462643383279502884L;
static LD theta(LD t){ return t/2*logl(t/(2*PI)) - t/2 - PI/8 + 1/(48*t) + 7/(5760*t*t*t); }
static LD dtheta(LD t){ return 0.5L*logl(t/(2*PI)) - 1/(48*t*t); }
static LD C0f(LD p){ LD c=cosl(2*PI*p); if(fabsl(c)<1e-9L){ return 0.5L*(C0f(p+1e-7L)+C0f(p-1e-7L)); } return cosl(2*PI*(p*p-p-1.0L/16))/c; }
static LD d3(LD p,LD h){ return (C0f(p+2*h)-2*C0f(p+h)+2*C0f(p-h)-C0f(p-2*h))/(2*h*h*h); }
static LD d2(LD p,LD h){ return (C0f(p+h)-2*C0f(p)+C0f(p-h))/(h*h); }
static LD d6(LD p,LD h){ LD s=0; LD c[7]={1,-6,15,-20,15,-6,1}; for(int k=0;k<7;k++) s+=c[k]*C0f(p+(k-3)*h); return s/powl(h,6); }
static long NMAX; static LD *lnn, *isq;
static LD Z(LD t){
  LD tau=sqrtl(t/(2*PI)); long N=(long)floorl(tau); LD p=tau-N; LD th=theta(t); LD s=0;
  for(long n=1;n<=N;n++) s+=isq[n]*cosl(th - t*lnn[n]);
  s*=2;
  LD c0=C0f(p), c1=-d3(p,1e-3L)/(96*PI*PI), c2=d6(p,2e-2L)/(18432*PI*PI*PI*PI)+d2(p,1e-3L)/(64*PI*PI);
  return s + ((N-1)%2?-1:1)*powl(tau,-0.5L)*(c0 + c1/tau + c2/(tau*tau));
}
static LD gram(long n, LD guess){ LD t=guess; for(int i=0;i<60;i++){ LD f=theta(t)-n*PI; t-=f/dtheta(t); if(fabsl(f)<1e-12L) break;} return t; }
static LD root(LD a, LD b, LD fa, LD fb){ /* Illinois regula falsi */
  int side=0; for(int i=0;i<100;i++){ LD c=(a*fb-b*fa)/(fb-fa); if(!(c>a&&c<b)) c=(a+b)/2; LD fc=Z(c);
    if(fc==0) return c;
    if((fc>0)==(fb>0)){ b=c; fb=fc; if(side==-1) fa/=2; side=-1; } else { a=c; fa=fc; if(side==1) fb/=2; side=1; }
    if(b-a<4e-18L*b) break; }
  return (a*fb-b*fa)/(fb-fa); }
/* scan [a,b] with K steps, write roots, return count */
static FILE*OUT; static LD THS;
static int scan(LD a, LD fa, LD b, LD fb, int K, long n, LD *buf){
  int zin=0; LD x=a, fx=fa;
  for(int k=1;k<=K;k++){ LD y=a+(b-a)*k/K; LD fy=(k==K)?fb:Z(y);
    if((fx>0)!=(fy>0)) buf[zin++]=root(x,y,fx,fy);
    x=y; fx=fy; }
  return zin; }
int main(int argc,char**argv){
  LD T0=strtold(argv[1],0); long want=atol(argv[2]); FILE*out=fopen(argv[3],"w"); int K0=argc>4?atoi(argv[4]):12; OUT=out;
  NMAX=(long)(sqrtl(T0*4/(2*PI)))+10; lnn=malloc(sizeof(LD)*(NMAX+1)); isq=malloc(sizeof(LD)*(NMAX+1));
  for(long n=1;n<=NMAX;n++){ lnn[n]=logl((LD)n); isq[n]=1/sqrtl((LD)n); }
  long n0=(long)ceill(theta(T0)/PI); LD g=gram(n0,T0);
  while(1){ LD zg=Z(g); if(((n0%2)?-zg:zg)>0) break; n0++; g=gram(n0,g); }
  LD gs=g, ths=theta(gs); long ns=n0, count=0, n=n0, gram_bad=0, rescued=0, unresolved=0;
  /* walk Rosser blocks: from a good Gram point to the next good one; block of m intervals must hold m zeros */
  LD bt[4096]; LD bf[4096]; long bn[4096]; LD zb[8192]; long zi[8192];
  LD gprev=g, fprev=Z(g);
  while(1){
    int m=0; bt[0]=gprev; bf[0]=fprev; bn[0]=n;
    while(1){ LD gn=gram(n+m+1,bt[m]+PI/dtheta(bt[m])); LD fn=Z(gn); m++; bt[m]=gn; bf[m]=fn; bn[m]=n+m;
      if((((n+m)%2)?-fn:fn)>0 || m>=4000) break; }
    int K=K0, tot=0;
    for(int pass=0;pass<3;pass++){
      tot=0;
      for(int j=0;j<m;j++){ LD buf[64]; int c=scan(bt[j],bf[j],bt[j+1],bf[j+1],K,bn[j],buf);
        for(int q=0;q<c&&tot<8192;q++){ zb[tot]=buf[q]; zi[tot]=bn[j]; tot++; } }
      if(tot==m) break; if(pass==0&&tot!=m) rescued++; K*=8; }
    if(tot!=m) unresolved++;
    for(int q=0;q<tot;q++){ fprintf(OUT,"%.15Lf %.12Lf %ld\n",zb[q],(theta(zb[q])-ths)/PI,zi[q]); }
    for(int j=0;j<m;j++){ /* count intervals with != 1 zero (Gram's law) */
      int c=0; for(int q=0;q<tot;q++) if(zi[q]==bn[j]) c++; if(c!=1) gram_bad++; }
    count+=tot; n+=m; gprev=bt[m]; fprev=bf[m];
    if(count>=want) break;
  }
  fprintf(stderr,"start_gram %ld %.6Lf end_gram %ld %.6Lf zeros %ld expected %ld gram_intervals_not_one %ld rosser_blocks_rescanned %ld unresolved %ld\n",ns,gs,n,gprev,count,n-ns,gram_bad,rescued,unresolved);
  fclose(out); return 0;
}
