!>
!! @file
!! @brief Contains module m_nn_source

#:include 'macros.fpp'
#:include 'nn.fpp'

!> @brief Learned source term. The toolchain generates module nn_model from the case's nn_model_file (an ONNX model, via roseNNa)
!! and writes its widths and input stencil to nn.fpp. Per cell, the model reads the primitive variables nn_in(1:NN_N_VAR) over the
!! cells within NN_RX, NN_RY, NN_RZ of it (nn_stencil; 0 reads the cell alone), ordered by variable, then z, y, x offset with x
!! fastest, and its outputs are added to the RHS of equations nn_out(1:NN_N_OUT). Outputs flagged nn_out_positive must not drive
!! their conserved variable negative within one time step; where one would, the cell's whole output vector is scaled down, which
!! keeps any exchange between equations conservative. Each SSP Runge-Kutta stage is a forward-Euler step of at most dt, so the bound
!! holds for the step. A recurrent model (nn_state = NN_N_STATE > 0) also reads a per-cell state after its inputs and returns the
!! next state after its outputs, the layout roseNNa gives an LSTM's (h, c); the state advances once per time step, from stage 1,
!! whose input is the step's starting state. Without a model (NN_MODEL = False) the module is empty.

#:set NS = NN_N_STATE
#:set NPO = NN_N_OUT - NN_N_STATE

module m_nn_source

    #:if NN_MODEL
        use m_derived_types
        use m_global_parameters
        use m_mpi_common, only: s_prohibit_abort
        use nn_model, only: nn_infer

        implicit none

        private; public :: s_initialize_nn_source_module, s_finalize_nn_source_module, s_compute_nn_source

        #:if NS > 0
            !> Per interior cell: the recurrent state every stage reads, and the next one stage 1 computes
            real(wp), allocatable, dimension(:,:,:,:) :: nn_state, nn_state_next
            $:GPU_DECLARE(create='[nn_state, nn_state_next]')
        #:endif

    contains

        !> Check the variable indices against sys_size and the stencil against the ghost cells, which the case file does not know.
        impure subroutine s_initialize_nn_source_module

            @:PROHIBIT(any(nn_in(1:${NN_N_VAR}$) > sys_size) .or. any(nn_out(1:${NPO}$) > sys_size), &
                       & "nn_in and nn_out must be variable indices in 1..sys_size")
            @:PROHIBIT(${max(NN_RX, NN_RY, NN_RZ)}$ > buff_size, "nn_stencil must not exceed the ghost-cell buffer (buff_size)")
            #:if NS > 0
                @:ALLOCATE(nn_state(1:${NS}$, 0:m, 0:n, 0:p))
                @:ALLOCATE(nn_state_next(1:${NS}$, 0:m, 0:n, 0:p))
                nn_state = 0._wp
                nn_state_next = 0._wp
                $:GPU_UPDATE(device='[nn_state, nn_state_next]')
            #:endif

        end subroutine s_initialize_nn_source_module

        !> Release the recurrent state.
        impure subroutine s_finalize_nn_source_module

            #:if NS > 0
                @:DEALLOCATE(nn_state, nn_state_next)
            #:endif

        end subroutine s_finalize_nn_source_module

        !> Add the model's outputs to the RHS in every interior cell.
        !! @param rhs_vf     Right-hand-side accumulator (inout)
        !! @param q_cons_vf  Conserved variables, for the positivity limit
        !! @param q_prim_vf  Primitive variables, the model's inputs
        !! @param bounds     Interior cell bounds
        !! @param stage      Runge-Kutta stage; stage 1 commits and advances the recurrent state
        subroutine s_compute_nn_source(rhs_vf, q_cons_vf, q_prim_vf, bounds, stage)

            type(scalar_field), dimension(sys_size), intent(inout) :: rhs_vf
            type(scalar_field), dimension(sys_size), intent(in)    :: q_cons_vf, q_prim_vf
            type(int_bounds_info), dimension(1:3), intent(in)      :: bounds
            integer, intent(in)                                    :: stage
            integer, dimension(${NN_N_VAR}$)                       :: in_idx
            integer, dimension(${NPO}$)                            :: out_idx
            logical, dimension(${NPO}$)                            :: out_pos
            real(wp), dimension(${NN_N_IN}$)                       :: nn_x
            real(wp), dimension(${NN_N_OUT}$)                      :: nn_y
            real(wp)                                               :: theta
            integer                                                :: i, j, x, y, z, dx, dy, dz

            in_idx = nn_in(1:${NN_N_VAR}$)
            out_idx = nn_out(1:${NPO}$)
            out_pos = nn_out_positive(1:${NPO}$)

            #:if NS > 0
                if (stage == 1) then  ! commit the state the previous step's stage 1 computed
                    $:GPU_PARALLEL_LOOP(collapse=4)
                    do z = bounds(3)%beg, bounds(3)%end
                        do y = bounds(2)%beg, bounds(2)%end
                            do x = bounds(1)%beg, bounds(1)%end
                                do i = 1, ${NS}$
                                    nn_state(i, x, y, z) = nn_state_next(i, x, y, z)
                                end do
                            end do
                        end do
                    end do
                    $:END_GPU_PARALLEL_LOOP()
                end if
            #:endif

            $:GPU_PARALLEL_LOOP(collapse=3, private='[i, j, dx, dy, dz, nn_x, nn_y, theta]', &
                                & copyin='[bounds, in_idx, out_idx, out_pos]')
            do z = bounds(3)%beg, bounds(3)%end
                do y = bounds(2)%beg, bounds(2)%end
                    do x = bounds(1)%beg, bounds(1)%end
                        j = 0
                        $:GPU_LOOP(parallelism='[seq]')
                        do i = 1, ${NN_N_VAR}$
                            $:GPU_LOOP(parallelism='[seq]')
                            do dz = -${NN_RZ}$, ${NN_RZ}$
                                $:GPU_LOOP(parallelism='[seq]')
                                do dy = -${NN_RY}$, ${NN_RY}$
                                    $:GPU_LOOP(parallelism='[seq]')
                                    do dx = -${NN_RX}$, ${NN_RX}$
                                        j = j + 1
                                        nn_x(j) = q_prim_vf(in_idx(i))%sf(x + dx, y + dy, z + dz)
                                    end do
                                end do
                            end do
                        end do
                        #:if NS > 0
                            $:GPU_LOOP(parallelism='[seq]')
                            do i = 1, ${NS}$
                                nn_x(j + i) = nn_state(i, x, y, z)
                            end do
                        #:endif
                        call nn_infer(nn_x, nn_y)
                        theta = 1._wp
                        $:GPU_LOOP(parallelism='[seq]')
                        do i = 1, ${NPO}$
                            if (out_pos(i) .and. nn_y(i) < 0._wp) then
                                theta = min(theta, max(q_cons_vf(out_idx(i))%sf(x, y, z), 0._wp)/(-dt*nn_y(i)))
                            end if
                        end do
                        $:GPU_LOOP(parallelism='[seq]')
                        do i = 1, ${NPO}$
                            rhs_vf(out_idx(i))%sf(x, y, z) = rhs_vf(out_idx(i))%sf(x, y, z) + theta*nn_y(i)
                        end do
                        #:if NS > 0
                            if (stage == 1) then
                                $:GPU_LOOP(parallelism='[seq]')
                                do i = 1, ${NS}$
                                    nn_state_next(i, x, y, z) = nn_y(${NPO}$ + i)
                                end do
                            end if
                        #:endif
                    end do
                end do
            end do
            $:END_GPU_PARALLEL_LOOP()

        end subroutine s_compute_nn_source
    #:else
        implicit none
    #:endif
end module m_nn_source
