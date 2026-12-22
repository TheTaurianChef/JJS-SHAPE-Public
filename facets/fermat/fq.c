#include <stdio.h>
#include <stdlib.h>
typedef unsigned long long u64; typedef unsigned __int128 u128;
u64 pw(u64 b,u64 e,u64 m){u128 r=1,x=b%m;while(e){if(e&1)r=r*x%m;x=x*x%m;e>>=1;}return (u64)r;}
int main(){int N=1000000;char*c=calloc(N+1,1);for(int i=2;i*i<=N;i++)if(!c[i])for(int j=i*i;j<=N;j+=i)c[j]=1;
 for(int k=2;k<=10;k++){long cnt=0,zeros=0;double s=0;long bins[10]={0};
  for(long p=3;p<=N;p++){if(c[p]||k%p==0)continue;u64 m=(u64)p*p;u64 v=pw(k,p-1,m);u64 q=(v-1)/p; /* mod p */
   cnt++;double f=(double)q/p;s+=f;bins[(int)(f*10)]++;if(q==0){zeros++;printf("k=%d zero at p=%ld (p mod 12=%ld)\n",k,p,p%12);}}
  printf("k=%d primes %ld mean q/p %.4f zeros %ld deciles:",k,cnt,s/cnt,zeros);for(int b=0;b<10;b++)printf(" %.4f",(double)bins[b]/cnt);printf("\n");}
 /* mod-12 / twin split for k=2 */
 double sm[12]={0};long cm[12]={0},ct=0;double st=0;
 for(long p=5;p<=N;p++){if(c[p])continue;u64 q=(pw(2,p-1,(u64)p*p)-1)/p;double f=(double)q/p;sm[p%12]+=f;cm[p%12]++;if(p+2<=N&&!c[p+2]){st+=f;ct++;}}
 for(int r=1;r<12;r+=2)if(cm[r])printf("k=2 p%%12=%d n=%ld mean %.4f\n",r,cm[r],sm[r]/cm[r]);printf("k=2 lower twins n=%ld mean %.4f\n",ct,st/ct);
 /* x^3+1 roots */
 long bad=0;for(long p=5;p<=20000;p++){if(c[p])continue;int r=0;for(long x=0;x<p;x++)if(((u128)x*x%p*x+1)%p==0)r++;int pred=(p%3==1)?3:1;if(r!=pred)bad++;}
 printf("x^3+1 roots law violations (5<=p<=20000): %ld\n",bad);}
