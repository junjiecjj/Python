function reflect_patch = Reflect_sea_distribute(BandWidth,prf, lambda, re_num, azi_num, dis_num, azi_step,r_step,hight,c_velocity,sita,gama,beta,distribute_array,clasify,theta0,phi0,theta_0,phi_0,platform_v);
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
      dis_phi_g = asin(hight./ r_dis);%%%每个距离单元的俯仰角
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
            if(map_h_flag)
             dis_phi(n)=asin(sin(dis_phi_g(n))-map_h_data(n,m)./r_dis(n));
            else
             dis_phi(n)=dis_phi_g(n);
            end
%             patch_acreage = 0.5 * azi_step* (2 * r_dis(n) * r_step + r_step^2);
            patch_acreage=r_step.*azi_step.*r_dis(n);%%反射系数
            sigma0 = Sigma0_sea(dis_phi(n), lambda, clasify);  %单位面积RCS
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
dis_phi_g(fix(dis_num/2) + 1) = dis_phi_g(fix(dis_num/2) + 1)+ azi_step/100000;%防止溢出antena_gain 中产生NaN
dis_theta = theta0+(ceil(-(azi_num/2)) : ceil(azi_num/2)-1) .* azi_step;%%%每个距离单元的方位角
if(sita*180/pi<azi_num)
dis_theta(fix(azi_num/2) + 1 +sita*180/pi) = dis_theta(fix(azi_num/2) + 1)+azi_step/100000;%防止溢出antena_gain 中产生NaN
else
dis_theta(fix(azi_num/2) + 1 ) = dis_theta(fix(azi_num/2) + 1)+azi_step/100000;%防止溢出antena_gain 中产生NaN    
end
distribute_array = reshape(distribute_array,re_num,dis_num , azi_num);
temp = lambda / sqrt(((4*pi)^3));
reflect_patch = zeros(re_num,dis_num , azi_num);
R_x=[cos(sita),sin(sita),0; -sin(sita),cos(sita),0; 0,0,1];
R_y=[cos(gama),0,-sin(gama);0,1,0;sin(gama),0,cos(gama)];

for k = 1 : re_num
    for m = 1 : azi_num
        for n = 1 : dis_num
            if(map_h_flag)
             dis_phi(n)=asin(sin(dis_phi_g(n))-map_h_data(n,m)./r_dis(n));
            else
             dis_phi(n)=dis_phi_g(n);
            end
%             patch_acreage = 0.5 * azi_step* (2 * r_dis(n) * r_step + r_step^2);
            patch_acreage=r_step.*azi_step.*r_dis(n);%%反射系数
            sigma0 = Sigma0_sea(dis_phi(n), lambda, clasify);  %单位面积RCS
            dopple = 2*c_velocity./lambda+2*platform_v *( cos(gama)*cos(sita)*cos(dis_theta(m)) * cos(dis_phi(n))+ cos(gama)*sin(sita)*cos(dis_phi(n))*sin(dis_theta(m))-sin(dis_phi(n))*sin(gama))./ lambda;
            R_z=[cos(dis_theta(m))*cos(dis_phi(n));cos(dis_phi(n))*sin(dis_theta(m));sin(dis_phi(n))];
            R_com=R_x*R_y*R_z;
            theta_phi(2) =asin(R_com(3));
            theta_phi(1) = acos(R_com(1)/cos(theta_phi(2)));
            antena_gain = Antena_gain(theta0,phi0,theta_0,phi_0, theta_phi); %天线增益
            reflect_patch(k,n,m) = temp * sqrt(sigma0* patch_acreage * antena_gain ) * distribute_array(k,n,m)*exp(j*2*pi*dopple*(k-1)/prf) ./ (r_dis(n).^2);
        end
    end
    waitbar(k/re_num);
end
end
