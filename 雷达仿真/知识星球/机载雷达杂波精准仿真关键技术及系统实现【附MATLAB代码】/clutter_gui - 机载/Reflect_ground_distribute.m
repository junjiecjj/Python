wefunction reflect_patch=Reflect_ground_distribute(BandWidth,prf, lambda, re_num, azi_num, dis_num, azi_step,r_step,hight,c_velocity,sita,gama,beta,distribute_array,clasify,theta0,phi0,theta_0,phi_0,platform_v,frequence0)
%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%*******调制函数程序                                         ****************%
%*******Created by huo en lai                 ****************%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%
c=3e8;
dis_step=0.5*c/BandWidth;
global map_h_data;
global beamform_flag;
global borm_step_azi;
global borm_step_ele;
global beam_form_g;
global map_h_flag;
if(beamform_flag)
j = sqrt(-1);
r_distance=hight./sin(phi0);
if((r_distance-ceil(dis_num/2)* r_step)>hight)
      r_dis = r_distance + (ceil(-dis_num/2) : ceil(dis_num/2)-1) .*  r_step;
      dis_phi_g = asin(hight ./ r_dis);%%%每个距离单元的俯仰角
      dis_phi_g(fix(dis_num/2) + 1) = azi_step/100000;%防止溢出antena_gain 中产生NaN
 else
      r_dis=r_distance + (0 : dis_num-1) .*  r_step;
      dis_phi_g = asin(hight ./ r_dis);%%%每个距离单元的俯仰角
      dis_phi_g(1) =dis_phi_g(1)-azi_step;%防止溢出antena_gain 中产生NaN
end
dis_theta = theta0+(ceil(-(azi_num/2)) : ceil(azi_num/2)-1) .* azi_step;%%%每个距离单元的方位角
dis_theta(fix(azi_num/2) + 1) = dis_theta(fix(azi_num/2) + 1)+azi_step/100000;%防止溢出antena_gain 中产生NaN
distribute_array = reshape(distribute_array,re_num,dis_num , azi_num);
temp = lambda / sqrt(((4*pi)^3));
reflect_patch = zeros(re_num,dis_num , azi_num);
R_x=[cos(sita),sin(sita),0; -sin(sita),cos(sita),0; 0,0,1];
R_y=[cos(gama),0,-sin(gama);0,1,0;sin(gama),0,cos(gama)];
for k = 1 : re_num
    for m = 1 : azi_num
        for n = 1 : dis_num
%             patch_acreage = 0.5 * azi_step* (2 * r_dis(n) * r_step + r_step^2);
            if(map_h_flag)
             dis_phi(n)=asin(sin(dis_phi_g(n))-map_h_data(n,m)./r_dis(n));
            else
             dis_phi(n)=dis_phi_g(n);
            end
            patch_acreage=r_step.*azi_step.*r_dis(n);%%反射系数
            sigma0 = Sigma0_ground(dis_phi(n), lambda, clasify, frequence0);  %单位面积RCS
            dopple = 2*c_velocity./lambda+2*platform_v *( cos(gama)*cos(sita)*cos(dis_theta(m)) * cos(dis_phi(n))+ cos(gama)*sin(sita)*cos(dis_phi(n))*sin(dis_theta(m))-sin(dis_phi(n))*sin(gama))./ lambda;
            R_z=[cos(dis_theta(m))*cos(dis_phi(n));cos(dis_phi(n))*sin(dis_theta(m));sin(dis_phi(n))];
            R_com=R_x*R_y*R_z;
            theta_phi(2) =asin(R_com(3));
            theta_phi(1) = acos(R_com(1)/cos(theta_phi(2)));
            theta_num = fix((theta_phi(1))./borm_step_azi);
            phi_num = fix((theta_phi(2)+pi/2)./borm_step_ele);
            antena_gain = beam_form_g(phi_num,theta_num);
            reflect_patch(k,n,m) = temp * sqrt(sigma0* patch_acreage * antena_gain ) * distribute_array(k,n,m)*exp(j*2*pi*dopple*(k-1)/prf) ./ (r_dis(n).^2);
        end
    end
   waitbar(k/re_num);
end 
else
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
j = sqrt(-1);
r_distance=hight./sin(phi0);
 if((r_distance-ceil(dis_num/2)* r_step)>hight)
      r_dis = r_distance + (ceil(-dis_num/2) : ceil(dis_num/2)-1) .*  r_step;
      dis_phi_g = asin(hight ./ r_dis);%%%每个距离单元的俯仰角
      dis_phi_g(fix(dis_num/2) + 1) = azi_step/100000;%防止溢出antena_gain 中产生NaN
 else
      r_dis=r_distance + (0 : dis_num-1) .*  r_step;
      dis_phi_g = asin(hight ./ r_dis);%%%每个距离单元的俯仰角
      dis_phi_g(1) =dis_phi_g(1)-azi_step;%防止溢出antena_gain 中产生NaN
 end
dis_theta = theta0+(ceil(-(azi_num/2)) : ceil(azi_num/2)-1) .* azi_step;%%%每个距离单元的方位角
if(sita*180/pi<azi_num)
dis_theta(fix(azi_num/2) + 1 +sita*180/pi) = dis_theta(fix(azi_num/2) + 1)+azi_step/100000;%防止溢出antena_gain 中产生NaN
else
dis_theta(fix(azi_num/2) + 1 ) = dis_theta(fix(azi_num/2) + 1)+azi_step/100000;%防止溢出antena_gain 中产生NaN    
end
distribute_array = reshape(distribute_array,re_num,dis_num , azi_num);
temp = lambda / sqrt(((4*pi)^3));
reflect_patch = zeros(re_num,dis_num , azi_num);
% Re=4/3*6378e3;%地球等效半径
% R_max=sqrt(hight*(2*Re+hight));
% Ru=c/(2*prf);%%最大不模糊距离
% N_ru=ceil(R_max/Ru);%%模糊距离数
% if(N_ru>1)
% R_dis_blur=(1:dis_num)*r_step+N_ru*Ru;%%有模糊的距离环距离
% dis_phi_blur= asin(hight ./ R_dis_blur);
% dis_theta_blur=theta0+(ceil(-(azi_num/2)) : ceil(azi_num/2)-1) .* azi_step;%%%每个距离单元的方位角
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
R_x=[cos(sita),sin(sita),0; -sin(sita),cos(sita),0; 0,0,1];
R_y=[cos(gama),0,-sin(gama);0,1,0;sin(gama),0,cos(gama)];
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

for k = 1 : re_num 
    for m = 1 : azi_num
       for n = 1 : dis_num
%           patch_acreage = 0.5 * azi_step* (2 * r_dis(n) * r_step + r_step^2);
            if(map_h_flag)
             dis_phi(n)=asin(sin(dis_phi_g(n))-map_h_data(n,m)./r_dis(n));
            else
             dis_phi(n)=dis_phi_g(n);
            end
            patch_acreage=r_step.*azi_step.*r_dis(n);%%反射系数
            sigma0 = Sigma0_ground(dis_phi(n), lambda, clasify, frequence0);  %单位面积RCS
       %     dopple = 2*platform_v*cos(dis_theta(m)) * cos(dis_phi(n))/lambda;
            dopple = 2*c_velocity./lambda;%+2*platform_v *( cos(gama)*cos(sita)*cos(dis_theta(m)) * cos(dis_phi(n))+ cos(gama)*sin(sita)*cos(dis_phi(n))*sin(dis_theta(m))-sin(dis_phi(n))*sin(gama))./ lambda;
            R_z=[cos(dis_theta(m))*cos(dis_phi(n));cos(dis_phi(n))*sin(dis_theta(m));sin(dis_phi(n))];
            R_com=R_x*R_y*R_z;
            theta_phi(2) =asin(R_com(3));
            theta_phi(1) = acos(R_com(1)/cos(theta_phi(2)));
%             theta_phi(1) = dis_theta(m);
%             theta_phi(2) = dis_phi(n);
            antena_gain = Antena_gain(theta0,phi0,theta_0,phi_0, theta_phi); %天线增益
%           
%             reflect_patch(k,n,m) = temp * sigma0* patch_acreage * antena_gain * distribute_array(k,n,m)*exp(j*2*pi*dopple*(k-1)/prf) ./ (r_dis(n).^2);
            reflect_patch(k,n,m) = temp *sqrt( sigma0* patch_acreage )* antena_gain *1*exp(j*2*pi*dopple*(k-1)/prf) ./ (r_dis(n).^2);
        end
    end
    waitbar(k/re_num);
end
end
clear k;
clear n;
clear m;
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %%考虑载机天线挡板遮挡问题；俯仰向只考虑0~cloud_phi度，方位向考虑-60~60度
% %%一般天线方向俯仰指向小于60度，方位向指向考虑-60~60度
% %%距离向考虑从雷达斜距减去雷达高度开始的距离门到两倍斜距减去雷达距离的距离门
% %%假设地球表面为平面（对于星载不成立）
% cloud_phi=85*pi/180;%%俯仰角观察最大值
% cloud_theta=60*pi/180;%%方位观察范围（正向），反向一样大
% j=sqrt(-1);
% c=3e8;%光速
% Re=4/3*6378e3;%地球等效半径
% R0=hight./sin(cloud_phi);%雷达到杂波区中心的斜距
% %  R_min=8000;%hight/sin(pi/6);%%考虑遮挡。天线俯仰最大可看到的角度
% %  Ru=c/(2*prf);%%最大不模糊距离
% %  R_max=9000;%%最大观察距离
% %  dis_num=ceil((R_max-R_min)/r_step);%%距离门仿真最大个数（要求俯仰角不能太大，否则距离门太少或者为0）
% azi_step=1*pi/180;%lambda*prf/(2*re_num*platform_v);%%最小分辨率（比较苛刻）
% azi_num=ceil(cloud_theta/azi_step);%%方位门个数
% R_dis=R0+(ceil(-dis_num/2) : ceil(dis_num/2)-1) .*  r_step;%%每个距离环中心到雷达距离
% %R_dis=R_min+(0 : dis_num-1) .*  r_step;%%每个距离环中心到雷达距离
% dis_phi=asin(hight./R_dis);%%距离单元俯仰角范围（最大cloud_phi）.
% dis_theta=-cloud_theta+((1:azi_num)-0.5).*azi_step;%方位角范围（考虑-cloud_theta~cloud_theta度）；
% temp = lambda / sqrt(((4*pi)^3));
% reflect_patch = zeros(re_num,dis_num , azi_num);%%系统函数矩阵
% patch_acreage=r_step.*azi_step.*R_dis;%%反射系数
% distribute_array = reshape(distribute_array,re_num,dis_num , azi_num);
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% for k=1:re_num
%     for n = 1 : dis_num
%        for m = 1 : azi_num
%            sigma0= Sigma0_ground(dis_phi(n), lambda, clasify, frequence0);  %单位面积RCS 
%            dopple = 2*platform_v*cos(dis_theta(m)) * cos(dis_phi(n))/ lambda;%%散射单元时域多普勒频率
%            theta_phi(1)=dis_theta(m);
%            theta_phi(2)=dis_phi(n);
%            antena_gain=Antena_gain(theta0,phi0,theta_0,phi_0, theta_phi);
%            reflect_patch(k,n,m)=temp*sqrt(sigma0*patch_acreage(n))* distribute_array(k,n,m)*antena_gain*exp(j*2*pi*dopple*(k-1)./prf) / (R_dis(n)^2);
%         end
%     end
% end
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%