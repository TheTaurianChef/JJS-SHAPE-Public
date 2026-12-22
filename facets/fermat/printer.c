#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
int main(){
  const long N=1000000000L, S=1<<22; int r=(int)sqrt((double)N)+1;
  char *small=calloc(r+1,1); int *pr=malloc(sizeof(int)*r), np=0;
  for(int i=2;i<=r;i++) if(!small[i]){pr[np++]=i; for(long j=(long)i*i;j<=r;j+=i) small[j]=1;}
  int cls[8]={1,7,11,13,17,19,23,29}, idx[30]; for(int i=0;i<30;i++) idx[i]=-1; for(int i=0;i<8;i++) idx[cls[i]]=i;
  long cnt[8]={0}; double next=100; char *seg=malloc(S);
  for(long lo=0; lo<=N; lo+=S){ long hi=lo+S-1; if(hi>N) hi=N; memset(seg,0,S);
    for(int i=0;i<np;i++){ long p=pr[i]; if(p*p>hi) break; long st=((lo+p-1)/p)*p; if(st<p*p) st=p*p; for(long j=st;j<=hi;j+=p) seg[j-lo]=1; }
    for(long n=(lo<2?2:lo); n<=hi; n++){ if(!seg[n-lo]){ int k=idx[n%30]; if(k>=0) cnt[k]++; }
      if((double)n>=next){ printf("%ld",n); for(int k=0;k<8;k++) printf(" %ld",cnt[k]); printf("\n"); next*=1.122018454; } }
  }
  printf("%ld",N); for(int k=0;k<8;k++) printf(" %ld",cnt[k]); printf("\n");
  return 0; }
