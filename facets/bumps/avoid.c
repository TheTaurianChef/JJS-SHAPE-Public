// A(t), B(t) for chi mod 5 (order 4) and its mirror, via Euler-Maclaurin Hurwitz sums. (Jason Viera Sr. & Claude, 23 Dec 2026)
// usage: avoid t0 t1 step  -> prints t A B
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <complex.h>
static const double PHI=0.27678717944852262575;
static const double B2k[]={1.0/6,-1.0/30,1.0/42,-1.0/30,5.0/66,-691.0/2730,7.0/6,-3617.0/510,43867.0/798,-174611.0/330};
static double complex hurwitz(double complex s,double a,int N){
  double complex S=0; for(int n=0;n<N;n++) S+=cexp(-s*log(n+a));
  double x=N+a; double complex xs=cexp(-s*log(x));
  S+=x*xs/(s-1)+0.5*xs;
  double complex poch=s, term; double fact=2; // (s)_{2k-1}/(2k)!
  double complex xp=xs/x; // x^{-s-1}
  for(int k=1;k<=10;k++){
    term=B2k[k-1]/fact*poch*xp; S+=term;
    poch*=(s+2*k-1)*(s+2*k); fact*=(2*k+1)*(2*k+2); xp/=x*x;
  }
  return S;
}
static double imloggamma(double complex z){ // Stirling, shift up by 8
  double complex acc=0; for(int k=0;k<8;k++){acc+=clog(z); z+=1;}
  double complex lg=(z-0.5)*clog(z)-z+0.5*log(2*M_PI)+1/(12*z)-1/(360*z*z*z)+1/(1260*cpow(z,5))-1/(1680*cpow(z,7));
  return cimag(lg-acc);
}
int main(int argc,char**argv){
  double t0=atof(argv[1]),t1=atof(argv[2]),h=atof(argv[3]);
  double complex chi[5]={0,1,I,-I,-1};
  for(double t=t0;t<t1;t+=h){
    double complex s=0.5+I*t, sb=0.5-I*t; int N=(int)(fabs(t)/M_PI)+40;
    double complex L=0,Lm=0;
    for(int k=1;k<5;k++){ L+=chi[k]*hurwitz(s,k/5.0,N); Lm+=chi[k]*hurwitz(sb,k/5.0,N);}
    L*=cexp(-s*log(5.0)); Lm*=cexp(-sb*log(5.0));           // Lm = L(1/2 - it, chi);  L(1/2+it, chibar) = conj(Lm)
    double g=0.5*t*log(5/M_PI)+imloggamma((s+1)/2);
    double A=creal(cexp(I*(g-PHI))*L), B=creal(cexp(I*(g+PHI))*conj(Lm));
    printf("%.4f %.10e %.10e\n",t,A,B);
  }
}
