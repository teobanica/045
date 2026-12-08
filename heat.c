/* Metropolis sampling of the measure exp(-k f) du on U_N, with f = -sum log(N |u_ij|^2) >= 0, so that
   int exp(-k f) du = N^{N^2 k} I_N(k). Since d/dk log I_N(k) N^{N^2 k} = -E_k[f], the exponent lambda_N in
   I_N(k) ~ C N^{-N^2 k} k^{-lambda_N} is the limit of k E_k[f], that is, the specific heat at zero temperature.
   Moves: random rotations of 2 rows or 2 columns, with angles of size k^{-a}/(2 sqrt N), a random in [0.2,0.5].
   usage: ./heat start.txt k sweeps seed end.txt   (start.txt: N, then the N^2 entries, re im, of a unitary matrix)
   prints: N k mean(k f) standard_error acceptance */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <complex.h>
#define MAXN 32
static double complex u[MAXN][MAXN]; static int N;
static unsigned long long s[2];
static double rnd(void){ unsigned long long a=s[0],b=s[1]; s[0]=b; a^=a<<23; s[1]=a^b^(a>>17)^(b>>26); return ((s[1]+b)>>11)*(1.0/9007199254740992.0); }
static double gauss(void){ return sqrt(-2*log(rnd()+1e-300))*cos(2*M_PI*rnd()); }
static double energy(void){ double e=0; for(int i=0;i<N;i++) for(int j=0;j<N;j++){ double m=creal(u[i][j])*creal(u[i][j])+cimag(u[i][j])*cimag(u[i][j]); e-=log(N*m);} return e; }
int main(int argc,char**argv){
  if(argc<6){ fprintf(stderr,"usage: ./heat start.txt k sweeps seed end.txt\n"); return 1; }
  FILE*fp=fopen(argv[1],"r"); double k=atof(argv[2]); long sweeps=atol(argv[3]); s[0]=atoll(argv[4])*2654435761ULL+12345; s[1]=88172645463325252ULL;
  if(fscanf(fp,"%d",&N)!=1) return 1;
  for(int i=0;i<N;i++) for(int j=0;j<N;j++){ double a,b; if(fscanf(fp,"%lf %lf",&a,&b)!=2) return 1; u[i][j]=a+I*b; }
  fclose(fp); for(int i=0;i<100;i++) rnd();
  long burn=sweeps/5, acc=0, tot=0; int nb=20; double bsum[20]={0}; long bcnt[20]={0};
  double complex x[MAXN],y[MAXN];
  for(long t=0;t<sweeps;t++){
    for(int mv=0;mv<N*N;mv++){
      int a=(int)(rnd()*N), b=(int)(rnd()*(N-1)); if(b>=a) b++;
      int rows=rnd()<0.5; double eps=pow(k,-(0.2+0.3*rnd()))/(2*sqrt((double)N)), th=eps*gauss(), ph=2*M_PI*rnd();
      double c=cos(th); double complex sn=sin(th)*cexp(I*ph); double d=0;
      for(int j=0;j<N;j++){
        double complex p=rows?u[a][j]:u[j][a], q=rows?u[b][j]:u[j][b];
        x[j]=c*p-conj(sn)*q; y[j]=sn*p+c*q;
        double m0=creal(p)*creal(p)+cimag(p)*cimag(p), m1=creal(q)*creal(q)+cimag(q)*cimag(q);
        double n0=creal(x[j])*creal(x[j])+cimag(x[j])*cimag(x[j]), n1=creal(y[j])*creal(y[j])+cimag(y[j])*cimag(y[j]);
        d-=log(n0*n1/(m0*m1));
      }
      tot++;
      if(d<=0||rnd()<exp(-k*d)){ acc++; for(int j=0;j<N;j++){ if(rows){u[a][j]=x[j];u[b][j]=y[j];} else {u[j][a]=x[j];u[j][b]=y[j];} } }
    }
    if(t>=burn){ int bi=(int)((t-burn)*nb/(sweeps-burn)); bsum[bi]+=k*energy(); bcnt[bi]++; }
  }
  double m=0,v=0; for(int i=0;i<nb;i++){ bsum[i]/=bcnt[i]; m+=bsum[i]/nb; } for(int i=0;i<nb;i++) v+=(bsum[i]-m)*(bsum[i]-m);
  printf("%d %g %.4f %.4f %.3f\n",N,k,m,sqrt(v/(nb*(nb-1.0))),(double)acc/tot);
  fp=fopen(argv[5],"w"); fprintf(fp,"%d\n",N); for(int i=0;i<N;i++) for(int j=0;j<N;j++) fprintf(fp,"%.17g %.17g\n",creal(u[i][j]),cimag(u[i][j])); fclose(fp);
  return 0; }
