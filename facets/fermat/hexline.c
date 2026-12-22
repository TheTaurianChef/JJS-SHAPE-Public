#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
typedef unsigned __int128 u128; typedef uint64_t u64;
static u64 mulm(u64 a,u64 b,u64 m){return (u64)((u128)a*b%m);}
static u64 powm(u64 a,u64 e,u64 m){u64 r=1;a%=m;while(e){if(e&1)r=mulm(r,a,m);a=mulm(a,a,m);e>>=1;}return r;}
static u64 sqrtm(u64 a,u64 p){ /* Tonelli-Shanks, p odd prime, a QR */
  u64 q=p-1,s=0; while(!(q&1)){q>>=1;s++;}
  u64 z=2; while(powm(z,(p-1)/2,p)!=p-1) z++;
  u64 m=s,c=powm(z,q,p),t=powm(a,q,p),r=powm(a,(q+1)/2,p);
  while(t!=1){u64 i=0,tt=t; while(tt!=1){tt=mulm(tt,tt,p);i++;} u64 b=c; for(u64 j=0;j<m-i-1;j++) b=mulm(b,b,p); m=i;c=mulm(b,b,p);t=mulm(t,c,p);r=mulm(r,b,p);}
  return r;}
int main(int argc,char**argv){
  long N=atol(argv[1]);
  u64 *v=malloc((N+1)*sizeof(u64)); unsigned char *nf=calloc(N+1,1);
  for(long x=1;x<=N;x++) v[x]=(u64)x*x-x+1;
  char *comp=calloc(N+1,1); for(long i=2;(long)i*i<=N;i++) if(!comp[i]) for(long j=(long)i*i;j<=N;j+=i) comp[j]=1;
  long bad=0, nine=0; double cnt[2000]={0};
  for(long x=2;x<=N;x+=3){ if(v[x]%9==0) nine++; while(v[x]%3==0){v[x]/=3;nf[x]++;} }
  for(long p=5;p<=N;p++){ if(comp[p]) continue;
    if(p%6==5) continue;                      /* inert: never divides */
    u64 s=sqrtm(p-3,p); u64 inv2=(p+1)/2;
    u64 r[2]={mulm(1+s,inv2,p), mulm(1+p-s,inv2,p)};
    for(int k=0;k<2;k++){ for(long x=(long)(r[k]==0?p:r[k]);x<=N;x+=p){ if(v[x]%p){bad++;continue;} while(v[x]%p==0){v[x]/=p;nf[x]++;} if(p<2000) cnt[p]++; } }
  }
  long primes=0, leftover_bad=0;
  for(long x=1;x<=N;x++){ if(v[x]>1){ nf[x]++; if(v[x]%6!=1) leftover_bad++; } if(nf[x]==1 && ((u64)x*x-x+1)>1) primes++; }
  printf("N %ld  sieve-root errors %ld  values divisible by 9: %ld  big leftover factors not 1 mod 6: %ld\n",N,bad,nine,leftover_bad);
  printf("prime values x^2-x+1 (x<=N): %ld\n",primes);
  printf("split-prime frequencies (observed * p / 2, expect 1):");
  int shown=0; for(int p=7;p<2000&&shown<12;p++) if(cnt[p]>0){printf(" %d:%.4f",p,cnt[p]*p/2.0/N);shown++;}
  printf("\n");
  /* prime counts at checkpoints */
  return 0; }
