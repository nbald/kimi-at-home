module shmem
  use iso_c_binding
  implicit none
  private

  ! Lifecycle
  public :: shmem_init, shmem_finalize, shmem_my_pe, shmem_n_pes

  ! Synchronization
  public :: shmem_barrier_all, shmem_quiet, shmem_fence

  ! Symmetric heap
  public :: shmem_malloc, shmem_free, shmem_align

  ! Put (blocking)
  public :: shmem_int_put, shmem_float_put, shmem_double_put
  public :: shmem_put8, shmem_put32, shmem_put64, shmem_putmem

  ! Put (non-blocking)
  public :: shmem_int_put_nbi, shmem_float_put_nbi, shmem_putmem_nbi

  ! Get (blocking)
  public :: shmem_int_get, shmem_float_get, shmem_double_get
  public :: shmem_get8, shmem_get32, shmem_get64, shmem_getmem

  ! Get (non-blocking)
  public :: shmem_int_get_nbi, shmem_float_get_nbi, shmem_getmem_nbi

  ! Wait
  public :: shmem_int32_wait_until, shmem_int32_test

  ! Pointer
  public :: shmem_ptr

  interface

    ! -- Lifecycle --

    subroutine shmem_init() bind(C, name='shmem_init')
    end subroutine

    subroutine shmem_finalize() bind(C, name='shmem_finalize')
    end subroutine

    integer(c_int) function shmem_my_pe() bind(C, name='shmem_my_pe')
      import :: c_int
    end function

    integer(c_int) function shmem_n_pes() bind(C, name='shmem_n_pes')
      import :: c_int
    end function

    ! -- Synchronization --

    subroutine shmem_barrier_all() bind(C, name='shmem_barrier_all')
    end subroutine

    subroutine shmem_quiet() bind(C, name='shmem_quiet')
    end subroutine

    subroutine shmem_fence() bind(C, name='shmem_fence')
    end subroutine

    ! -- Symmetric heap --

    type(c_ptr) function shmem_malloc(nbytes) bind(C, name='shmem_malloc')
      import :: c_ptr, c_size_t
      integer(c_size_t), value :: nbytes
    end function

    subroutine shmem_free(ptr) bind(C, name='shmem_free')
      import :: c_ptr
      type(c_ptr), value :: ptr
    end subroutine

    type(c_ptr) function shmem_align(alignment, nbytes) &
        bind(C, name='shmem_align')
      import :: c_ptr, c_size_t
      integer(c_size_t), value :: alignment
      integer(c_size_t), value :: nbytes
    end function

    ! -- Put (blocking) --

    subroutine shmem_int_put(dest, source, nelems, pe) &
        bind(C, name='shmem_int_put')
      import :: c_int, c_size_t
      integer(c_int), intent(inout) :: dest(*)
      integer(c_int), intent(in)    :: source(*)
      integer(c_size_t), value      :: nelems
      integer(c_int), value         :: pe
    end subroutine

    subroutine shmem_float_put(dest, source, nelems, pe) &
        bind(C, name='shmem_float_put')
      import :: c_float, c_int, c_size_t
      real(c_float), intent(inout) :: dest(*)
      real(c_float), intent(in)    :: source(*)
      integer(c_size_t), value     :: nelems
      integer(c_int), value        :: pe
    end subroutine

    subroutine shmem_double_put(dest, source, nelems, pe) &
        bind(C, name='shmem_double_put')
      import :: c_double, c_int, c_size_t
      real(c_double), intent(inout) :: dest(*)
      real(c_double), intent(in)    :: source(*)
      integer(c_size_t), value      :: nelems
      integer(c_int), value         :: pe
    end subroutine

    subroutine shmem_put8(dest, source, nelems, pe) &
        bind(C, name='shmem_put8')
      import :: c_int, c_size_t, c_ptr
      type(*), intent(inout) :: dest(*)
      type(*), intent(in)    :: source(*)
      integer(c_size_t), value :: nelems
      integer(c_int), value    :: pe
    end subroutine

    subroutine shmem_put32(dest, source, nelems, pe) &
        bind(C, name='shmem_put32')
      import :: c_int, c_size_t
      type(*), intent(inout) :: dest(*)
      type(*), intent(in)    :: source(*)
      integer(c_size_t), value :: nelems
      integer(c_int), value    :: pe
    end subroutine

    subroutine shmem_put64(dest, source, nelems, pe) &
        bind(C, name='shmem_put64')
      import :: c_int, c_size_t
      type(*), intent(inout) :: dest(*)
      type(*), intent(in)    :: source(*)
      integer(c_size_t), value :: nelems
      integer(c_int), value    :: pe
    end subroutine

    subroutine shmem_putmem(dest, source, nbytes, pe) &
        bind(C, name='shmem_putmem')
      import :: c_int, c_size_t
      type(*), intent(inout)   :: dest(*)
      type(*), intent(in)      :: source(*)
      integer(c_size_t), value :: nbytes
      integer(c_int), value    :: pe
    end subroutine

    ! -- Put (non-blocking) --

    subroutine shmem_int_put_nbi(dest, source, nelems, pe) &
        bind(C, name='shmem_int_put_nbi')
      import :: c_int, c_size_t
      integer(c_int), intent(inout) :: dest(*)
      integer(c_int), intent(in)    :: source(*)
      integer(c_size_t), value      :: nelems
      integer(c_int), value         :: pe
    end subroutine

    subroutine shmem_float_put_nbi(dest, source, nelems, pe) &
        bind(C, name='shmem_float_put_nbi')
      import :: c_float, c_int, c_size_t
      real(c_float), intent(inout) :: dest(*)
      real(c_float), intent(in)    :: source(*)
      integer(c_size_t), value     :: nelems
      integer(c_int), value        :: pe
    end subroutine

    subroutine shmem_putmem_nbi(dest, source, nbytes, pe) &
        bind(C, name='shmem_putmem_nbi')
      import :: c_int, c_size_t
      type(*), intent(inout)   :: dest(*)
      type(*), intent(in)      :: source(*)
      integer(c_size_t), value :: nbytes
      integer(c_int), value    :: pe
    end subroutine

    ! -- Get (blocking) --

    subroutine shmem_int_get(dest, source, nelems, pe) &
        bind(C, name='shmem_int_get')
      import :: c_int, c_size_t
      integer(c_int), intent(inout) :: dest(*)
      integer(c_int), intent(in)    :: source(*)
      integer(c_size_t), value      :: nelems
      integer(c_int), value         :: pe
    end subroutine

    subroutine shmem_float_get(dest, source, nelems, pe) &
        bind(C, name='shmem_float_get')
      import :: c_float, c_int, c_size_t
      real(c_float), intent(inout) :: dest(*)
      real(c_float), intent(in)    :: source(*)
      integer(c_size_t), value     :: nelems
      integer(c_int), value        :: pe
    end subroutine

    subroutine shmem_double_get(dest, source, nelems, pe) &
        bind(C, name='shmem_double_get')
      import :: c_double, c_int, c_size_t
      real(c_double), intent(inout) :: dest(*)
      real(c_double), intent(in)    :: source(*)
      integer(c_size_t), value      :: nelems
      integer(c_int), value         :: pe
    end subroutine

    subroutine shmem_get8(dest, source, nelems, pe) &
        bind(C, name='shmem_get8')
      import :: c_int, c_size_t
      type(*), intent(inout) :: dest(*)
      type(*), intent(in)    :: source(*)
      integer(c_size_t), value :: nelems
      integer(c_int), value    :: pe
    end subroutine

    subroutine shmem_get32(dest, source, nelems, pe) &
        bind(C, name='shmem_get32')
      import :: c_int, c_size_t
      type(*), intent(inout) :: dest(*)
      type(*), intent(in)    :: source(*)
      integer(c_size_t), value :: nelems
      integer(c_int), value    :: pe
    end subroutine

    subroutine shmem_get64(dest, source, nelems, pe) &
        bind(C, name='shmem_get64')
      import :: c_int, c_size_t
      type(*), intent(inout) :: dest(*)
      type(*), intent(in)    :: source(*)
      integer(c_size_t), value :: nelems
      integer(c_int), value    :: pe
    end subroutine

    subroutine shmem_getmem(dest, source, nbytes, pe) &
        bind(C, name='shmem_getmem')
      import :: c_int, c_size_t
      type(*), intent(inout)   :: dest(*)
      type(*), intent(in)      :: source(*)
      integer(c_size_t), value :: nbytes
      integer(c_int), value    :: pe
    end subroutine

    ! -- Get (non-blocking) --

    subroutine shmem_int_get_nbi(dest, source, nelems, pe) &
        bind(C, name='shmem_int_get_nbi')
      import :: c_int, c_size_t
      integer(c_int), intent(inout) :: dest(*)
      integer(c_int), intent(in)    :: source(*)
      integer(c_size_t), value      :: nelems
      integer(c_int), value         :: pe
    end subroutine

    subroutine shmem_float_get_nbi(dest, source, nelems, pe) &
        bind(C, name='shmem_float_get_nbi')
      import :: c_float, c_int, c_size_t
      real(c_float), intent(inout) :: dest(*)
      real(c_float), intent(in)    :: source(*)
      integer(c_size_t), value     :: nelems
      integer(c_int), value        :: pe
    end subroutine

    subroutine shmem_getmem_nbi(dest, source, nbytes, pe) &
        bind(C, name='shmem_getmem_nbi')
      import :: c_int, c_size_t
      type(*), intent(inout)   :: dest(*)
      type(*), intent(in)      :: source(*)
      integer(c_size_t), value :: nbytes
      integer(c_int), value    :: pe
    end subroutine

    ! -- Wait --

    subroutine shmem_int32_wait_until(ivar, cmp, cmp_value) &
        bind(C, name='shmem_int32_wait_until')
      import :: c_int32_t, c_int
      integer(c_int32_t), intent(inout) :: ivar
      integer(c_int), value :: cmp
      integer(c_int32_t), value :: cmp_value
    end subroutine

    integer(c_int) function shmem_int32_test(ivar, cmp, cmp_value) &
        bind(C, name='shmem_int32_test')
      import :: c_int32_t, c_int
      integer(c_int32_t), intent(inout) :: ivar
      integer(c_int), value :: cmp
      integer(c_int32_t), value :: cmp_value
    end function

    ! -- Pointer --

    type(c_ptr) function shmem_ptr(target, pe) bind(C, name='shmem_ptr')
      import :: c_ptr, c_int
      type(*), intent(in) :: target(*)
      integer(c_int), value :: pe
    end function

  end interface

end module shmem
