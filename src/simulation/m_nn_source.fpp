!>
!! @file
!! @brief Contains module m_nn_source

#:include 'macros.fpp'
#:include 'nn.fpp'

!> @brief Learned pointwise source term. The toolchain generates module nn_model from the case's nn_model_file (an ONNX model, via
!! roseNNa) and writes its input and output widths to nn.fpp. Per cell, the model reads the primitive variables nn_in(1:NN_N_IN) and
!! its outputs are added to the RHS of equations nn_out(1:NN_N_OUT). Outputs flagged nn_out_positive must not drive their conserved
!! variable negative within one time step; where one would, the cell's whole output vector is scaled down, which keeps any exchange
!! between equations conservative. Each SSP Runge-Kutta stage is a forward-Euler step of at most dt, so the bound holds for the
!! step. Without a model (NN_MODEL = False) the module is empty.
module m_nn_source

    #:if NN_MODEL
        use m_derived_types
        use m_global_parameters
        use m_mpi_common, only: s_prohibit_abort
        use nn_model, only: nn_infer

        implicit none

        private; public :: s_initialize_nn_source_module, s_compute_nn_source

    contains

        !> Check the variable indices against sys_size, which the case file does not know.
        impure subroutine s_initialize_nn_source_module

            @:PROHIBIT(any(nn_in(1:${NN_N_IN}$) > sys_size) .or. any(nn_out(1:${NN_N_OUT}$) > sys_size), &
                       & "nn_in and nn_out must be variable indices in 1..sys_size")

        end subroutine s_initialize_nn_source_module

        !> Add the model's outputs to the RHS in every interior cell.
        !! @param rhs_vf     Right-hand-side accumulator (inout)
        !! @param q_cons_vf  Conserved variables, for the positivity limit
        !! @param q_prim_vf  Primitive variables, the model's inputs
        !! @param bounds     Interior cell bounds
        subroutine s_compute_nn_source(rhs_vf, q_cons_vf, q_prim_vf, bounds)

            type(scalar_field), dimension(sys_size), intent(inout) :: rhs_vf
            type(scalar_field), dimension(sys_size), intent(in)    :: q_cons_vf, q_prim_vf
            type(int_bounds_info), dimension(1:3), intent(in)      :: bounds
            integer, dimension(${NN_N_IN}$)                        :: in_idx
            integer, dimension(${NN_N_OUT}$)                       :: out_idx
            logical, dimension(${NN_N_OUT}$)                       :: out_pos
            real(wp), dimension(${NN_N_IN}$)                       :: nn_x
            real(wp), dimension(${NN_N_OUT}$)                      :: nn_y
            real(wp)                                               :: theta
            integer                                                :: i, x, y, z

            in_idx = nn_in(1:${NN_N_IN}$)
            out_idx = nn_out(1:${NN_N_OUT}$)
            out_pos = nn_out_positive(1:${NN_N_OUT}$)

            $:GPU_PARALLEL_LOOP(collapse=3, private='[i, nn_x, nn_y, theta]', copyin='[bounds, in_idx, out_idx, out_pos]')
            do z = bounds(3)%beg, bounds(3)%end
                do y = bounds(2)%beg, bounds(2)%end
                    do x = bounds(1)%beg, bounds(1)%end
                        $:GPU_LOOP(parallelism='[seq]')
                        do i = 1, ${NN_N_IN}$
                            nn_x(i) = q_prim_vf(in_idx(i))%sf(x, y, z)
                        end do
                        call nn_infer(nn_x, nn_y)
                        theta = 1._wp
                        $:GPU_LOOP(parallelism='[seq]')
                        do i = 1, ${NN_N_OUT}$
                            if (out_pos(i) .and. nn_y(i) < 0._wp) then
                                theta = min(theta, max(q_cons_vf(out_idx(i))%sf(x, y, z), 0._wp)/(-dt*nn_y(i)))
                            end if
                        end do
                        $:GPU_LOOP(parallelism='[seq]')
                        do i = 1, ${NN_N_OUT}$
                            rhs_vf(out_idx(i))%sf(x, y, z) = rhs_vf(out_idx(i))%sf(x, y, z) + theta*nn_y(i)
                        end do
                    end do
                end do
            end do
            $:END_GPU_PARALLEL_LOOP()

        end subroutine s_compute_nn_source
    #:else
        implicit none
    #:endif
end module m_nn_source
