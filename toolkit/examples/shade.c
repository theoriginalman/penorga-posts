// direct light of a small distant sun on fixed points, blocked by one capped cylinder and its cord. gcc -O3 -march=native -ffast-math -fopenmp
#include <math.h>
// P,N: n points; C centre; A axis(unit); R radius; Hh half length; D: ns light directions (towards the light); out: mean visibility*max(0,n.l)
void sun(int n,const float*P,const float*N,const unsigned char*self,const float*C,const float*A,float R,float Hh,float cr,const float*D,int ns,float*out){
#pragma omp parallel for schedule(static,4096)
 for(int i=0;i<n;i++){const float*p=P+3*i,*q=N+3*i;float s=0;float o[3]={p[0]-C[0],p[1]-C[1],p[2]-C[2]};float oa=o[0]*A[0]+o[1]*A[1]+o[2]*A[2];
  for(int k=0;k<ns;k++){const float*d=D+3*k;float nl=q[0]*d[0]+q[1]*d[1]+q[2]*d[2];if(nl<=0)continue;int hit=0;
   if(!self[i]){float da=d[0]*A[0]+d[1]*A[1]+d[2]*A[2];float t0=0,t1=1e6;
    if(fabsf(da)>1e-7f){float a=(-Hh-oa)/da,b=(Hh-oa)/da;if(a>b){float t=a;a=b;b=t;}if(a>t0)t0=a;if(b<t1)t1=b;}else if(fabsf(oa)>Hh)t1=-1;
    if(t0<t1){float u[3],v[3];for(int j=0;j<3;j++){u[j]=o[j]-oa*A[j];v[j]=d[j]-da*A[j];}float a=v[0]*v[0]+v[1]*v[1]+v[2]*v[2],b=u[0]*v[0]+u[1]*v[1]+u[2]*v[2],c=u[0]*u[0]+u[1]*u[1]+u[2]*u[2]-R*R;
     if(a<1e-9f)hit=c<0;else{float D2=b*b-a*c;if(D2>0){D2=sqrtf(D2);float x=(-b-D2)/a,y=(-b+D2)/a;if(x>t0)t0=x;if(y<t1)t1=y;hit=t0<t1;}}}
    if(!hit){float a=d[0]*d[0]+d[2]*d[2],b=o[0]*d[0]+o[2]*d[2],c=o[0]*o[0]+o[2]*o[2]-cr*cr,D2=b*b-a*c;if(D2>0){float t=-b/a;if(t>0&&o[1]+t*d[1]>R*.9f)hit=1;}}}
   if(!hit)s+=nl;}
  out[i]=s/ns;}}
