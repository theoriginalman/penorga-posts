// painted ocean: lagrangian projected grid, sum of waves, z-buffered triangles, per-pixel shading. gcc -O3 -march=native -ffast-math
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#define CL(x,a,b) ((x)<(a)?(a):(x)>(b)?(b):(x))
static inline float ss(float a,float b,float x){float u=CL((x-a)/(b-a),0,1);return u*u*(3-2*u);}
// vertices: gx,gz rest position; nw waves with kx,kz,phase(already at time t),amp,k ; gdz = row spacing
void waves(int n,const float*gx,const float*gz,const float*gdz,int nw,const float*kx,const float*kz,const float*ph,const float*am,const float*k,const float*ch,const float*bump,float*X,float*Y,float*Z,float*J){
 for(int o=0;o<n;o+=2048){int m=n-o<2048?n-o:2048;float y[2048]={0},dx[2048]={0},dz[2048]={0},a[2048]={0},b[2048]={0},c[2048]={0};
  for(int w=0;w<nw;w++){float K=k[w],lam=6.2831853f/K,ux=kx[w]/K,uz=kz[w]/K,A=am[w],Q=ch[w];if(A<1e-5f)continue;
   #pragma GCC ivdep
   for(int i=0;i<m;i++){float p=kx[w]*gx[o+i]+kz[w]*gz[o+i]-ph[w];float at=CL((lam/gdz[o+i]-2.0f)*.5f,0,1)*A;float s=sinf(p)*at,q=cosf(p)*at;y[i]+=q;dx[i]-=Q*ux*s;dz[i]-=Q*uz*s;float g=Q*K*q;a[i]-=g*ux*ux;b[i]-=g*uz*uz;c[i]-=g*ux*uz;}}
  for(int i=0;i<m;i++){X[o+i]=gx[o+i]+dx[i];Y[o+i]=y[i]+bump[o+i];Z[o+i]=gz[o+i]+dz[i];J[o+i]=(1+a[i])*(1+b[i])-c[i]*c[i];}}
}
static inline float tex(const float*t,int S,float u,float v){u-=floorf(u);v-=floorf(v);u*=S;v*=S;int i=u,j=v;float a=u-i,b=v-j;int i1=(i+1)&(S-1),j1=(j+1)&(S-1);i&=S-1;j&=S-1;return (1-b)*((1-a)*t[j*S+i]+a*t[j*S+i1])+b*((1-a)*t[j1*S+i]+a*t[j1*S+i1]);}
static inline void bil(const float*im,int W,int H,int C,float x,float y,float*o){x=CL(x,0,W-1.01f);y=CL(y,0,H-1.01f);int i=x,j=y;float a=x-i,b=y-j;const float*p=im+C*(j*W+i);for(int c=0;c<C;c++)o[c]=(1-b)*((1-a)*p[c]+a*p[c+C])+b*((1-a)*p[c+C*W]+a*p[c+C*W+C]);}
// P: 0 F,1 cx,2 hy(horizon row),3 camh, 4 storm, 5 rock plane z, 6 t, 7 scroll
void shade(int W,int H,int nc,int nr,const float*gx,const float*gz,const float*X,const float*Y,const float*Z,const float*foam,const float*P,const float*sky,int sw,int sh,const float*rock,int rw,int rh,const float*rp,const float*nzA,const float*nzB,int S,float*rgb,float*dep){
 float F=P[0],cx=P[1],hy=P[2],ch=P[3],st=P[4],D=P[5],scr=P[7];int n=nc*nr;float*sx=malloc(4*n),*sy=malloc(4*n),*N=malloc(12*n);int*id=malloc(4*W*H);float*ba=malloc(8*W*H);
 for(int i=0;i<W*H;i++){dep[i]=1e9;id[i]=-1;}
 for(int i=0;i<n;i++){float z=Z[i]<1?1:Z[i];sx[i]=cx+F*X[i]/z;sy[i]=hy-F*(Y[i]-ch)/z;}
 for(int r=0;r<nr;r++)for(int c=0;c<nc;c++){int i=r*nc+c,l=c?i-1:i,q=c<nc-1?i+1:i,u=r?i-nc:i,d=r<nr-1?i+nc:i;float ax=X[q]-X[l],ay=Y[q]-Y[l],az=Z[q]-Z[l],bx=X[d]-X[u],by=Y[d]-Y[u],bz=Z[d]-Z[u];float x=ay*bz-az*by,y=az*bx-ax*bz,z=ax*by-ay*bx;if(y<0){x=-x;y=-y;z=-z;}float l_=1/sqrtf(x*x+y*y+z*z+1e-12f);N[3*i]=x*l_;N[3*i+1]=y*l_;N[3*i+2]=z*l_;}
 for(int r=0;r<nr-1;r++)for(int c=0;c<nc-1;c++)for(int h=0;h<2;h++){int i=r*nc+c;int v0=h?i+1:i,v1=h?i+nc+1:i+1,v2=i+nc;if(Z[v0]<1||Z[v1]<1||Z[v2]<1)continue;
  float x0=sx[v0],y0=sy[v0],x1=sx[v1],y1=sy[v1],x2=sx[v2],y2=sy[v2];float A=(x1-x0)*(y2-y0)-(x2-x0)*(y1-y0);if(fabsf(A)<1e-6f)continue;
  int a=ceilf(fminf(x0,fminf(x1,x2))),b=floorf(fmaxf(x0,fmaxf(x1,x2))),e=ceilf(fminf(y0,fminf(y1,y2))),f=floorf(fmaxf(y0,fmaxf(y1,y2)));if(a<0)a=0;if(e<0)e=0;if(b>W-1)b=W-1;if(f>H-1)f=H-1;
  for(int y=e;y<=f;y++)for(int x=a;x<=b;x++){float w1=((x-x0)*(y2-y0)-(x2-x0)*(y-y0))/A,w2=((x1-x0)*(y-y0)-(x-x0)*(y1-y0))/A;if(w1<-1e-4f||w2<-1e-4f||w1+w2>1.0001f)continue;float z=Z[v0]+w1*(Z[v1]-Z[v0])+w2*(Z[v2]-Z[v0]);int k=y*W+x;if(z<dep[k]){dep[k]=z;id[k]=2*i+h;ba[2*k]=w1;ba[2*k+1]=w2;}}}
 for(int k=0;k<W*H;k++){if(id[k]<0)continue;int i=id[k]/2,h=id[k]&1;int v[3]={h?i+1:i,h?i+nc+1:i+1,i+nc};float w[3]={1-ba[2*k]-ba[2*k+1],ba[2*k],ba[2*k+1]};float p[3]={0},nn[3]={0},lx=0,lz=0,fo=0;
  for(int j=0;j<3;j++){int q=v[j];p[0]+=w[j]*X[q];p[1]+=w[j]*Y[q];p[2]+=w[j]*Z[q];lx+=w[j]*gx[q];lz+=w[j]*gz[q];fo+=w[j]*foam[q];for(int c=0;c<3;c++)nn[c]+=w[j]*N[3*q+c];}
  float dist=p[2],fade=1/(1+dist/45);
  // brush marks: long horizontal strokes fixed to the water
  float s1=tex(nzB,S,lx/21.f+scr,lz/9.f),s2=tex(nzB,S,lx/7.3f-scr,lz/2.9f+.37f),s3=tex(nzB,S,lx/2.7f+scr,lz/1.05f+.71f);float rg=(.045f+.10f*st)*(1-.6f*CL((dist-110)/250,0,1));
  nn[0]+=rg*(.6f*s1*(1-fade*.3f)+.8f*s2*fade+.7f*s3*fade*fade);nn[2]+=rg*(.9f*s1+1.0f*tex(nzB,S,lx/6.1f+.5f,lz/2.3f-scr)*fade+.7f*tex(nzB,S,lx/2.2f,lz/.9f+scr)*fade*fade);
  float l=1/sqrtf(nn[0]*nn[0]+nn[1]*nn[1]+nn[2]*nn[2]);for(int c=0;c<3;c++)nn[c]*=l;
  float vx=p[0],vy=p[1]-ch,vz=p[2];l=1/sqrtf(vx*vx+vy*vy+vz*vz);vx*=l;vy*=l;vz*=l;float vn=vx*nn[0]+vy*nn[1]+vz*nn[2];float co=CL(-vn,.0f,1);float rx=vx-2*vn*nn[0],ry=vy-2*vn*nn[1],rz=vz-2*vn*nn[2];if(ry<.015f)ry=.015f+.25f*(.015f-ry);
  float fr=.02f+.98f*powf(1-co,5);float sc[3];float ez=rz>.12f?rz:.12f;bil(sky,sw,sh,3,(rx/ez*F*.75f+cx)/W*sw,sh-1-(ry/ez*F*.62f)/hy*sh,sc);
  // the rock in the water
  float ra=0;if(rz>.02f&&p[2]<D){float tt=(D-p[2])/rz,hx=p[0]+rx*tt,hhy=p[1]+ry*tt;float u=(hx-rp[0])/rp[2]*rw,q=(rp[1]-hhy)/rp[3]*rh;if(u>1&&q>1&&u<rw-2&&q<rh-2){float o[4];bil(rock,rw,rh,4,u,q,o);ra=o[3];for(int c=0;c<3;c++)sc[c]=sc[c]*(1-ra)+o[c]*ra*.9f;}}
  float lit=.80f-.30f*st;float back=CL(vz*nn[2]*1.3f+.12f,0,1);float up=CL((p[1]+.3f)/3.4f,0,1);float body[3]={17,27,26},teal[3]={40,84,74};float str=1+.20f*s1+.15f*s2*fade;float sss=st*(up*up*(.25f+1.0f*back)+.10f*up)*(1-.4f*co);float o[3];
  float nearD=1-.42f*CL((40-dist)/30,0,1);
  for(int c=0;c<3;c++)o[c]=(body[c]*(1.25f-.35f*st)+teal[c]*sss)*str*nearD+sc[c]*fr*(.50f-.13f*st)*(1+.10f*s2);
  {float g=.3f*o[0]+.55f*o[1]+.15f*o[2];for(int k2=0;k2<3;k2++)o[k2]=g+(o[k2]-g)*.86f;}
  // foam: lace that opens and closes on the water
  fo*=.84f;if(fo>.01f){float a=tex(nzA,S,lx/11.f,lz/11.f)*.5f+tex(nzA,S,lx/4.1f+.3f,lz/4.1f)*.33f+tex(nzA,S,lx/1.6f,lz/1.6f+.6f)*.17f*(.4f+.6f*fade);float cov=ss(1.02f-fo*1.05f,1.20f-fo*1.02f,a);float shd=.40f+.62f*CL(.55f*nn[1]-.45f*nn[0]+.25f*nn[2]+.35f*back,0,1);float th=CL(fo*1.2f,0,1);cov*=.45f+.5f*th;float fc[3]={176,188,190};for(int c=0;c<3;c++)o[c]=o[c]*(1-cov)+fc[c]*(1.06f-.16f*st)*shd*(1+.10f*s3+.10f*s2)*cov;}
  float hz=CL((dist-140)/900,0,1);for(int c=0;c<3;c++)rgb[3*k+c]=o[c];rgb[3*k+0]+=hz*(52-o[0]);rgb[3*k+1]+=hz*(64-o[1]);rgb[3*k+2]+=hz*(62-o[2]);(void)lit;}
 free(sx);free(sy);free(N);free(id);free(ba);}
// soft drops, motion-stretched
void splat(int n,const float*x,const float*y,const float*vx,const float*vy,const float*r,const float*m,float*buf,int W,int H){
 for(int i=0;i<n;i++){float L=sqrtf(vx[i]*vx[i]+vy[i]*vy[i]);int k=CL((int)(L/(r[i]*.9f+.2f))+1,1,9);for(int s=0;s<k;s++){float u=k>1?(s/(k-1.f)-.5f):0,px=x[i]+vx[i]*u,py=y[i]+vy[i]*u,R=r[i],g=1/(2*R*R*.36f);int a=(int)floorf(px-R*1.6f),b=(int)ceilf(px+R*1.6f),c=(int)floorf(py-R*1.6f),d=(int)ceilf(py+R*1.6f);if(a<0)a=0;if(c<0)c=0;if(b>W-1)b=W-1;if(d>H-1)d=H-1;for(int yy=c;yy<=d;yy++)for(int xx=a;xx<=b;xx++){float q=((xx-px)*(xx-px)+(yy-py)*(yy-py))*g;if(q<5)buf[yy*W+xx]+=m[i]/k*expf(-q);}}}}
