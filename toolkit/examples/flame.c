// small 2D smoke and fire solver, cells, one call = one substep
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define I(x,y) ((y)*W+(x))
static inline float smp(const float*f,int W,int H,float x,float y){if(x<0)x=0;if(y<0)y=0;if(x>W-1.001f)x=W-1.001f;if(y>H-1.001f)y=H-1.001f;int i=x,j=y;float a=x-i,b=y-j;const float*p=f+I(i,j);return (1-b)*((1-a)*p[0]+a*p[1])+b*((1-a)*p[W]+a*p[W+1]);}
static void adv(float*f,const float*u,const float*v,int W,int H,float dt,float*t1,float*t2,int mc){
 for(int y=0;y<H;y++)for(int x=0;x<W;x++)t1[I(x,y)]=smp(f,W,H,x-dt*u[I(x,y)],y-dt*v[I(x,y)]);
 if(!mc){memcpy(f,t1,4*W*H);return;}
 for(int y=0;y<H;y++)for(int x=0;x<W;x++){int k=I(x,y);float back=smp(t1,W,H,x+dt*u[k],y+dt*v[k]);float r=t1[k]+.5f*(f[k]-back);
  float px=x-dt*u[k],py=y-dt*v[k];if(px<0)px=0;if(py<0)py=0;if(px>W-1.001f)px=W-1.001f;if(py>H-1.001f)py=H-1.001f;int i=px,j=py;const float*p=f+I(i,j);float lo=fminf(fminf(p[0],p[1]),fminf(p[W],p[W+1])),hi=fmaxf(fmaxf(p[0],p[1]),fmaxf(p[W],p[W+1]));t2[k]=r<lo?lo:r>hi?hi:r;}
 memcpy(f,t2,4*W*H);}
void step(float*u,float*v,float*T,float*S,float*P,const float*sT,const float*sS,const float*wind,const float*fx,int W,int H,float dt,float buoy,float vort,float cool,float diss){
 int N=W*H;float*a=malloc(4*N),*b=malloc(4*N),*c=malloc(4*N),*d=calloc(N,4);
 for(int k=0;k<N;k++){T[k]=fmaxf(T[k],sT[k]);S[k]+=dt*sS[k];v[k]-=dt*(buoy*T[k]+buoy*.10f*S[k]);u[k]+=dt*fx[k]*(T[k]+.3f*S[k]);}
 for(int y=0;y<H;y++)for(int x=0;x<W;x++){float r=.018f*dt;u[I(x,y)]+=r*(wind[y]-u[I(x,y)]);v[I(x,y)]*=1-.010f*dt;}
 for(int y=1;y<H-1;y++)for(int x=1;x<W-1;x++)d[I(x,y)]=.5f*(v[I(x+1,y)]-v[I(x-1,y)]-u[I(x,y+1)]+u[I(x,y-1)]);
 for(int y=2;y<H-2;y++)for(int x=2;x<W-2;x++){int k=I(x,y);float gx=.5f*(fabsf(d[k+1])-fabsf(d[k-1])),gy=.5f*(fabsf(d[k+W])-fabsf(d[k-W])),l=sqrtf(gx*gx+gy*gy)+1e-5f;float m=fminf(1,T[k]+S[k]);u[k]+=dt*vort*m*gy/l*d[k];v[k]-=dt*vort*m*gx/l*d[k];}
 memcpy(a,u,4*N);memcpy(b,v,4*N);float*u0=malloc(4*N),*v0=malloc(4*N);memcpy(u0,u,4*N);memcpy(v0,v,4*N);
 adv(u,u0,v0,W,H,dt,a,c,1);adv(v,u0,v0,W,H,dt,a,c,1);
 for(int y=1;y<H-1;y++)for(int x=1;x<W-1;x++){int k=I(x,y);d[k]=-.5f*(u[k+1]-u[k-1]+v[k+W]-v[k-W])*.0f-(u[k]-u[k-1]+v[k]-v[k-W]);}
 for(int it=0;it<50;it++)for(int rb=0;rb<2;rb++)for(int y=1;y<H-1;y++)for(int x=1+((y+rb)&1);x<W-1;x+=2){int k=I(x,y);float n=.25f*(P[k-1]+P[k+1]+P[k-W]+P[k+W]+d[k]);P[k]+=1.7f*(n-P[k]);}
 for(int y=1;y<H-1;y++)for(int x=1;x<W-1;x++){int k=I(x,y);u[k]-=P[k+1]-P[k];v[k]-=P[k+W]-P[k];}
 adv(T,u,v,W,H,dt,a,c,1);adv(S,u,v,W,H,dt,a,c,1);
 for(int k=0;k<N;k++){float t=T[k];T[k]=fmaxf(0,t-dt*cool*(.35f+t*t*1.1f));S[k]=fmaxf(0,S[k]*(1-diss*dt)-dt*.0006f);}
 free(a);free(b);free(c);free(d);free(u0);free(v0);}
