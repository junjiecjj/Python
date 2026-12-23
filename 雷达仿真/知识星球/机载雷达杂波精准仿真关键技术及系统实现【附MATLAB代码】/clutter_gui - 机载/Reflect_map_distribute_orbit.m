function clutter =  Reflect_map_distribute_orbit(radar_time,dem_dis_step,dem_azi_step,Va,l,x,y,z,clutter_x,clutter_y,clutter_z,Ru,prf, lambda, re_num,dis_step,azi_step,theta_0,phi_0)
%%假定一个时间点内雷达基本不动
global dem_array_sigma; %%%距离*方位
global dem_array_hight; %%%距离*方位
global beamform_flag;
global beam_form_f;
global borm_step_azi;
global borm_step_ele;
global theta0;
global phi0;
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%---DEM中各点的坐标—————————————
dem_array_sigma=double(dem_array_sigma);
dem_array_hight=double(dem_array_hight);
 M=size(dem_array_sigma,2);
 N=size(dem_array_sigma,1);
 span_dis=N*dem_dis_step;
 span_azi=M*dem_azi_step;
 
 for m=1:M
      for n=1:N
        dem_x(n,m)=clutter_x+dem_azi_step*(m-ceil(M/2));
        dem_y(n,m)=clutter_y+dem_dis_step*(n-ceil(N/2));
        dem_z(n,m)=dem_array_hight(n,m);
      end
 end 
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
j=sqrt(-1);
c=3e8;
R0 = sqrt((x(1)-clutter_x)^2+(y(1)-clutter_y)^2+(z(1)-clutter_z)^2);%雷达到目标斜距
H  = z(1)-clutter_z; %雷达相对于目标的高度
Re = 8504e3;%地球半径
phi0 = asin(H/R0+(R0^2-H^2)/(2*R0*(Re+H))); %目标在惯性坐标系中的俯仰角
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
if(span_dis/2>R0)
    Rmin=H;
else
Rmin=R0-0.5*sqrt(span_dis^2+span_azi^2);
end
Rmax=R0+0.5*sqrt(span_dis^2+span_azi^2);
span_sita=2*atan(0.5*sqrt(span_dis^2+span_azi^2)/sqrt((x(1)-clutter_x)^2+(y(1)-clutter_y)^2));
azi_num=ceil(span_sita/azi_step);
dis_num=ceil((Rmax-Rmin)/dis_step);
R = Rmin: dis_step : Rmax; 	% 各个距离环对应的斜
R_ref = Rmin: dis_step : Ru+Rmin;      % 无模糊参考距离门
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
for n=1:dis_num
    n
    for m=1:azi_num
        theta(m)=theta0+(m-ceil(azi_num/2))*azi_step;
        x_scat(n,m)=R(n)*sin(theta(m));%190
        y_scat(n,m)=R(n)*cos(theta(m));%10
        if((x_scat(n,m)>max(max(dem_x))||x_scat(n,m)<min(min(dem_x)))||(y_scat(n,m)>max(max(dem_y))||y_scat(n,m)<min(min(dem_y))))
          sigma_dem(n,m)=eps;
          hight_dem(n,m)=eps;
          phi(n,m)= asin(H./R(n));  %每一个距离环对应的高低角
        else
        [flag_x flag_y]=find((((dem_x-x_scat(n,m))>0)&((dem_x-x_scat(n,m))<=dem_dis_step)).*(((dem_y-y_scat(n,m))>0)&((dem_y-y_scat(n,m))<=dem_dis_step)));
        hight_dem(n,m)= dem_array_sigma(flag_x,flag_y);
        phi(n,m)= asin((H-hight_dem(n,m))./R(n));  %每一个距离环对应的高低角
        if(n>1)
         if(phi(n,m)>phi(n-1,m))
           sigma_dem(n,m)=eps;
         else
           sigma_dem(n,m)= dem_array_sigma(flag_x,flag_y);
         end
        else
           sigma_dem(n,m)= dem_array_sigma(flag_x,flag_y);
        end
        end
    end
    
end
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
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
%---------------各散射单元天线方向图增益-------------
         % --- sinc 函数形成天线方向图 ---
% F1 = sin(2*pi/theta_0*(theta-theta0+eps))./(2*pi/theta_0*(theta-theta0+eps));
% F2 = sin(2*pi/phi_0*(phi-phi0+eps))./(2*pi/phi_0*(phi-phi0+eps));
% F = F2.'*F1;               % 单向工作时的天线方向图
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
temp = lambda / sqrt(((4*pi)^3));
clutter = zeros(re_num,L); % 单个相干处理时间内的杂波数据矩阵
patch = zeros(re_num,length(theta));
for n = 1 : length(R)
    for m = 1 : length(theta)
           Vx_dop=Va(1).*cos(phi(n,m)).*cos(theta(m));
           Vy_dop=Va(2).*cos(phi(n,m)).*sin(theta(m));
           Vz_dop=-Va(3).*sin(phi(n,m));
           dopple_f = 2.*(Vx_dop+Vy_dop-Vz_dop)./lambda;
           theta_phi(1)=theta(m);
           theta_phi(2)=phi(n,m);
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
     patch(:,m) = exp(j*2*pi*randn)*temp *sqrt(sigma_dem(n,m))* F(n,m)/ (R(n).^2)*exp(j*2*pi*dopple_f*radar_time(l)).*exp(j*2*pi*dopple_f*(((1:re_num)'-1)/prf));
    end
     reflect_patch(:,n)=sum((patch),2);
    clutter(:,ind_p_num(n)) = clutter(:,ind_p_num(n)) + reflect_patch(:,n);
waitbar(n/length(R));
end


% figure();mesh(abs(clutter))