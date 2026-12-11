#include <math.h>
#include <stddef.h>
static const double *KT; static int KM; static double W2;
static inline double K(double s){ s=fabs(s); if(s>=W2) return 0.0; double t=s/W2*(KM-1); int i=(int)t; if(i>=KM-1) return KT[KM-1]; double f=t-i; return KT[i]*(1-f)+KT[i+1]*f; }
static size_t lb(const double*a,size_t n,double v){size_t lo=0,hi=n;while(lo<hi){size_t m=(lo+hi)/2;if(a[m]<v)lo=m+1;else hi=m;}return lo;}
void terms(double w,const double*ktab,int km,const double*xs,int nx,const double*ls,const double*lw,size_t np,double*arch,double*prime){
  KT=ktab;KM=km;W2=2*w; const double EG=0.5772156649015329;
  for(int i=0;i<nx;i++){
    double x=xs[i],h0=K(x),top=x+2*w; int n=(x<2*w)?40001:4001; double a=1e-8,h=(top-a)/(n-1),s=0;
    for(int j=0;j<n;j++){double u=a+j*h,hev=0.5*(K(u-x)+K(u+x));double f=(h0*exp(-2*u)-hev*exp(-0.5*u))/(1-exp(-2*u));s+=(j==0||j==n-1)?0.5*f:f;}
    s*=h; arch[i]=-EG*h0+2*(s-0.5*h0*log(1-exp(-2*top)));
    size_t k0=lb(ls,np,x-2*w),k1=lb(ls,np,x+2*w); double p=0;
    for(size_t k=k0;k<k1;k++) p+=lw[k]*K(ls[k]-x);
    if(x<2*w){ size_t b1=lb(ls,np,-x+2*w); for(size_t k=0;k<b1;k++) p+=lw[k]*K(ls[k]+x);}
    prime[i]=-p;
  }
}
