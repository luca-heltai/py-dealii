#ifndef FIXTURE_RANK
#  error Define FIXTURE_RANK
#endif

extern "C" unsigned int
dealii_ufl_input_count_v1()
{
  return FIXTURE_RANK == 0 ? 4 : FIXTURE_RANK == 1 ? 1 : 0;
}

extern "C" unsigned int
dealii_ufl_output_count_v1()
{
  return FIXTURE_RANK == 2 ? 4 : 1;
}

extern "C" int
dealii_ufl_pointwise_v1(const double *input, double *output)
{
  if (FIXTURE_RANK == 0)
    output[0] = input[0] + input[1] + input[2] + input[3];
  else if (FIXTURE_RANK == 1)
    output[0] = input[0];
  else
    {
      output[0] = output[3] = 1;
      output[1] = output[2] = 0;
    }
  return 0;
}
