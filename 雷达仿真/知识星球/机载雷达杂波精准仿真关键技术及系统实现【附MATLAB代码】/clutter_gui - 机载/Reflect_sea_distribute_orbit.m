function clutter =  Reflect_sea_distribute_orbit(radar_time,Rmin,Rmax,l,f3db,p,q,Va,x,y,z,clutter_x,clutter_y,clutter_z,Ru,prf, lambda, re_num,dis_step,azi_step,c_velocity,distribute_array,clasify,theta_0,phi_0,radar_Lr,Radar_P)
%%假定一个时间点内雷达基本不动
global beamform_flag;
global beam_form_f;
global borm_step_azi;
global borm_step_ele;
global theta0;
global phi0;
global distribute_array;
j=sqrt(-1);
c=3e8;
R0 = sqrt((x(1)-clutter_x)^2+(y(1)-clutter_y)^2+(z(1)-clutter_z)^2);%雷达到目标斜距
H  = z(1)-clutter_z; %雷达相对于目标的高度
Re = 8504e3;%地球半径
phi0 = asin(H/R0+(R0^2-H^2)/(2*R0*(Re+H))); %目标在惯性坐标系中的俯仰角
% Rmax=sqrt(2*H*Re);
R = Rmin+eps: dis_step : Rmax; 	% 各个距离环对应的斜
R_ref = Rmin+eps: dis_step : Ru+Rmin+eps;      % 无模糊参考距离门
if(Rmax-Rmin>Ru)
L  = length(R_ref)-1;      %距离门个数  
for i=1:length(R)
ind_p_num(i)=mod(i,L);
if(ind_p_num(i)==0);
    ind_p_num(i)=L;
end
end
else
  L=length(R);
  ind_p_num=linspace(1,L,L);
end
phi = asin(H./R+(R.^2-H^2)./(2.*R.*(Re+H)));  %每一个距离环对应的高低角
    %   -------  指向的方位角   -------
if (clutter_x-x(1)) > 0
    theta0 = atan((clutter_y-y(1))/(clutter_x-x(1)));
elseif (clutter_x-x(1)) == 0 && (clutter_y-y(1)) > 0
    theta0 = pi/2;
elseif (clutter_x-x(1)) == 0 && (clutter_y-y(1)) < 0
    theta0 = -pi/2;
elseif (clutter_x-x(1)) < 0
    theta0 = pi + atan((clutter_y-y(1))/(clutter_x-x(1)));
end
theta = theta0 + linspace(-90,90,pi/azi_step)/180*pi;
%---------------各散射单元天线方向图增益-------------
         % --- sinc 函数形成天线方向图 ---
% F1 = sin(2*pi/theta_0*(theta-theta0+eps))./(2*pi/theta_0*(theta-theta0+eps));
% F2 = sin(2*pi/phi_0*(phi-phi0+eps))./(2*pi/phi_0*(phi-phi0+eps));
% F = F2.'*F1;               % 单向工作时的天线方向图
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%----------------分布杂波序列生成——--------------------------
 switch clasify(5)%%幅度分布
          case 1%%瑞利
             distribute_array = Rayleigh_distribute(length(theta)*length(R),p, f3db,clasify);
          case 2%%对数
             distribute_array = Log_normal_distribute(length(theta)*length(R),p,q,f3db,clasify);
          case 3%%韦伯
             distribute_array  = Weibull_distribute(length(theta)*length(R),p,q, f3db,clasify);
          case 4%%K
             distribute_array  = K_distribute(length(theta)*length(R),q,f3db,clasify);
          otherwise
end  
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%temp = lambda / sqrt(((4*pi)^3));
radar_Lr=10^(radar_Lr/10);
temp = Radar_P*lambda / sqrt(((4*pi)^3))/radar_Lr;
patch_acreage=dis_step.*azi_step.*R;%%反射系数
reflect_patch = zeros(re_num,length(R)); % 单个相干处理时间内的杂波数据矩阵
clutter = zeros(re_num,L); % 单个相干处理时间内的杂波数据矩阵
distribute_array = reshape(distribute_array,length(R),length(theta));
patch = zeros(re_num,length(theta));
for n = 1 : length(R)
    sigma0 = Sigma0_sea(phi(n), lambda, clasify);  %单位面积RCS 
    for m = 1 : length(theta)
           Vx_dop=Va(1).*cos(phi(n)).*cos(theta(m));
           Vy_dop=Va(2).*cos(phi(n)).*sin(theta(m));
           Vz_dop=-Va(3).*sin(phi(n));
            theta_phi(1)=theta(m);
           theta_phi(2)=phi(n);
           if(beamform_flag)
            theta_num = floor((theta_phi(1)-theta0+pi)./borm_step_azi);
            if(theta_num>floor(2*pi/borm_step_azi))theta_num=floor(2*pi/borm_step_azi);end
            if(theta_num==0)theta_num=1;end
            phi_num = floor((theta_phi(2)-phi0+pi)./borm_step_ele);
            if(phi_num>floor(2*pi/borm_step_ele))phi_num=floor(2*pi/borm_step_ele);end
            if(phi_num==0)phi_num=1;end
            F(n,m) = beam_form_f(phi_num,theta_num);
           else
            F(n,m)=Antena_gain(theta0,phi0,theta_0,phi_0, theta_phi);
           end
           dopple_f = 2.*(Vx_dop+Vy_dop-Vz_dop)./lambda+2*c_velocity/lambda;
     patch(:,m) = temp *sqrt( sigma0* patch_acreage(n))* abs(F(n,m))*(distribute_array(n,m))/ (R(n).^2)*exp(j*2*pi*dopple_f*radar_time(l)).*exp(j*2*pi*dopple_f*(((1:re_num)'-1)/prf));
    end
     reflect_patch(:,n)=sum((patch),2);
    clutter(:,ind_p_num(n)) = clutter(:,ind_p_num(n)) + reflect_patch(:,n);
waitbar(n/length(R));
end
% % %%%%%%%%
%  figure(1)
%   mesh((abs(clutter)));axis tight;xlabel('距离');  ylabel('脉冲');zlabel('杂波功率（dB）'); title('杂波距离脉冲图')
% %